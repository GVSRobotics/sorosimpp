// Viewer: video recording and screenshots.
#include "sorosimpp/viz/Viewer.hpp"

#include "ViewerInternal.hpp"

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include "sorosimpp/viz/PngWriter.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        // ./recordings, created if missing.
        std::filesystem::path recordings_dir()
        {
            const std::filesystem::path dir("recordings");
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            return dir;
        }

        // ffmpeg on the PATH, or (Windows) in WinGet's folder, which a running shell may not have on
        // its PATH yet. "" if not found.
        string resolve_ffmpeg()
        {
#if defined(_WIN32)
            if (FILE* p = _popen("where ffmpeg 2>NUL", "r"))
            {
                char buf[512];
                bool found = fgets(buf, sizeof(buf), p) != nullptr;
                _pclose(p);
                if (found) return "ffmpeg";
            }
            if (const char* local_app_data = std::getenv("LOCALAPPDATA"))
            {
                std::filesystem::path shim =
                    std::filesystem::path(local_app_data) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe";
                std::error_code ec;
                if (std::filesystem::exists(shim, ec))
                    return "\"" + shim.string() + "\"";
            }
            return "";
#else
            if (FILE* p = popen("command -v ffmpeg 2>/dev/null", "r"))
            {
                char buf[512];
                bool found = fgets(buf, sizeof(buf), p) != nullptr;
                pclose(p);
                if (found) return "ffmpeg";
            }
            return "";
#endif
        }
        // The current framebuffer as a PNG file (rows flipped: OpenGL's run bottom to top).
        void save_framebuffer(const string& path, int w, int h)
        {
            vector<unsigned char> px(static_cast<size_t>(w) * h * 3), flipped(px.size());
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
            const size_t row = static_cast<size_t>(w) * 3;
            for (int y = 0; y < h; ++y)
                std::copy_n(px.data() + static_cast<size_t>(h - 1 - y) * row, row, flipped.data() + static_cast<size_t>(y) * row);
            if (write_png(path, w, h, flipped)) cout << "Image saved: " << path << "\n";
            else cerr << "Could not write " << path << "\n";
        }
    } // namespace

    namespace viewer_detail
    {
        string timestamp()
        {
            const std::time_t now = std::time(nullptr);
            std::tm tm{};
#ifdef _WIN32
            localtime_s(&tm, &now);
#else
            localtime_r(&now, &tm);
#endif
            char text[32];
            std::strftime(text, sizeof(text), "%Y%m%d_%H%M%S", &tm);
            return text;
        }
    }

    // Frames go straight into ffmpeg, which compresses them as they come.
    void Viewer::start_recording(const string& name)
    {
        if (record_file_) stop_recording(); // restart cleanly if already recording

        int fbw = 0, fbh = 0;
        glfwGetFramebufferSize(window_, &fbw, &fbh);
        if (fbw <= 0 || fbh <= 0)
        {
            cerr << "[REC] Cannot start recording: window has no framebuffer.\n";
            return;
        }

        const string ffmpeg = resolve_ffmpeg();
        if (ffmpeg.empty())
        {
            cerr << "[REC] ffmpeg not found: install it to record videos (Windows: winget install Gyan.FFmpeg).\n";
            return;
        }

        const std::filesystem::path dir = recordings_dir();
        record_mp4_path_ = (dir / (name + ".mp4")).string();
        record_log_path_ = (dir / (name + ".log")).string();

        // vflip: OpenGL rows run bottom to top. zerolatency and a small GOP bound the encoder's
        // buffering. stderr goes to a log file, deleted when the video is fine.
        ostringstream cmd;
        cmd << ffmpeg << " -y -loglevel error -f rawvideo -pixel_format rgb24 -video_size "
            << fbw << "x" << fbh << " -framerate " << record_fps_ << " -i - -vf vflip -pix_fmt yuv420p -c:v libx264"
            << " -preset ultrafast -tune zerolatency -g 120 -movflags +faststart \""
            << record_mp4_path_ << "\" 2>\"" << record_log_path_ << "\"";
#if defined(_WIN32)
        // cmd.exe strips the outermost pair of quotes of the line: give it one to strip.
        const string wrapped = "\"" + cmd.str() + "\"";
        record_file_ = _popen(wrapped.c_str(), "wb");
#else
        record_file_ = popen(cmd.str().c_str(), "w");
#endif
        if (!record_file_)
        {
            cerr << "[REC] Failed to launch ffmpeg -- recording not started.\n";
            return;
        }

        record_width_ = fbw;
        record_height_ = fbh;
        n_record_frames_ = 0;
        record_next_time_ = std::numeric_limits<double>::quiet_NaN();
        record_buf_.assign(static_cast<size_t>(fbw) * static_cast<size_t>(fbh) * 3, 0);
        cout << "[REC] Recording to " << record_mp4_path_ << " (" << fbw << "x" << fbh
             << ") -- press R again to stop.\n";
    }

    void Viewer::stop_recording()
    {
        if (!record_file_) return;
#if defined(_WIN32)
        const int rc = _pclose(record_file_);
#else
        const int rc = pclose(record_file_);
#endif
        record_file_ = nullptr;

        std::error_code ec;
        const bool exists = std::filesystem::exists(record_mp4_path_, ec);
        const uintmax_t bytes = exists ? std::filesystem::file_size(record_mp4_path_, ec) : 0;
        cout << "[REC] Stopped recording " << n_record_frames_ << " frames -> " << record_mp4_path_
             << " (ffmpeg exit=" << rc << ", file " << (exists ? "exists" : "MISSING")
             << ", " << bytes << " bytes)\n";

        if (rc == 0 && exists && bytes > 0)
        {
            std::filesystem::remove(record_log_path_, ec);
        }
        else if (std::ifstream log{record_log_path_}; log)
        {
            cerr << "[REC] ffmpeg stderr (" << record_log_path_ << "):\n" << log.rdbuf() << "\n";
        }
    }

    void Viewer::capture_scene(int fbw, int fbh, double sim_time, long long n_steps)
    {
        if (record_file_ && (fbw != record_width_ || fbh != record_height_))
        {
            cerr << "[REC] Window resized during recording: stopped.\n";
            stop_recording();
        }
        if (record_file_)
        {
            // One frame per 1/record_fps_ of simulated time, repeated if rendering fell behind, so
            // the video plays in real time.
            const double period = 1.0 / record_fps_;
            const double clock = n_steps >= 0 ? sim_time : glfwGetTime();
            if (!(clock >= record_next_time_ - period)) record_next_time_ = clock; // first frame, or a reset
            if (clock >= record_next_time_)
            {
                glPixelStorei(GL_PACK_ALIGNMENT, 1);
                glReadPixels(0, 0, fbw, fbh, GL_RGB, GL_UNSIGNED_BYTE, record_buf_.data());
                for (; clock >= record_next_time_; record_next_time_ += period)
                {
                    fwrite(record_buf_.data(), 1, record_buf_.size(), record_file_);
                    ++n_record_frames_;
                }
            }
        }
        if (!scene_shot_path_.empty())
        {
            save_framebuffer(scene_shot_path_, fbw, fbh);
            scene_shot_path_.clear();
        }
    }

    void Viewer::capture_window(int fbw, int fbh)
    {
        if (screenshot_path_.empty()) return;
        save_framebuffer(screenshot_path_, fbw, fbh);
        screenshot_path_.clear();
    }
}
