#include "Options.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <sstream>

using namespace std;
namespace fs = std::filesystem;

namespace sorosimpp
{
    namespace
    {
        enum class Kind { Flag, Number, Positive, Choice, Text };

        // One option: --flag on the command line, or --set key=value when flag is empty.
        struct Spec
        {
            const char* flag;
            const char* key;
            Kind kind;
            const char* value;    // value shown in the help; for Choice the allowed values: a|b
            const char* fallback; // default shown in the help
            const char* help;
        };

        const Spec OPTIONS[] = {
            {"--headless", "headless", Kind::Flag, "", "off", "no window: run for --time and print the timings"},
            {"--time", "T", Kind::Positive, "s", "the scene's", "length of a headless run or a recording"},
            {"--dt", "dt", Kind::Positive, "s", "the scene's", "time step"},
            {"--formulation", "formulation", Kind::Choice, "compliant|ncp", "the scene's", "contact formulation"},
            {"--solver", "solver", Kind::Choice, "icf|admm", "of the formulation", "its solver: icf (compliant) or admm (ncp)"},
            {"--integrator", "integrator", Kind::Choice, "imex|implicit", "the scene's", "implicit: only without contacts, joint limits and unilateral cables"},
            {"--speed", "speed", Kind::Text, "x", "1", "run speed, times real time, or max"},
            {"--record", "record", Kind::Text, "name", "", "record t = 0 .. --time to recordings/<name>.mp4 (needs ffmpeg) and exit"},
            {"--screenshot", "screenshot", Kind::Text, "file", "", "save the window as a PNG at --at and exit"},
            {"--at", "at", Kind::Number, "s", "2", "time of --screenshot"},
            {"--equilibrium", "equilibrium", Kind::Flag, "", "off", "no window: solve the static equilibrium with both methods"},
            {"--fetch", "fetch", Kind::Flag, "", "off", "download missing robot packages without asking"},
            {"--floor", "add_floor", Kind::Flag, "", "off", "robot file: a floor, with the robot just above it"},
            {"--floating", "floating", Kind::Flag, "", "off", "robot file: a free base"},
            {"--no-joint-limits", "no_joint_limits", Kind::Flag, "", "off", "robot file: do not enforce the joint limits"},
            {"--control", "control", Kind::Choice, "motion|effort|passive", "passive", "robot file: how the joints it leaves passive are driven"},
        };

        const Spec MODEL[] = {
            {"", "world", Kind::Text, "file", "", "another file instead of the scene's own (its controller is kept)"},
            {"", "skip_meshes", Kind::Flag, "", "off", "do not ask for missing visual meshes"},
            {"", "mu", Kind::Number, "", "the world's", "contact friction coefficient"},
            {"", "k", Kind::Number, "N/m", "the world's", "contact stiffness"},
            {"", "c", Kind::Number, "N s/m", "the world's", "contact damping (Kelvin-Voigt)"},
            {"", "d", Kind::Number, "s/m", "the world's", "contact dissipation (Hunt-Crossley)"},
            {"", "eps_s", Kind::Number, "m/s", "the world's", "stiction velocity"},
            {"", "mu_roll", Kind::Number, "m", "the world's", "rolling resistance"},
            {"", "mu_spin", Kind::Number, "m", "the world's", "spinning resistance"},
            {"", "noroll", Kind::Flag, "", "off", "no rolling and spinning resistance"},
            {"", "merge", Kind::Number, "m", "the scene's", "contacts of neighbouring cells merged below this distance"},
            {"", "spec_margin", Kind::Number, "m", "the scene's", "gap below which a pair enters the contact solve"},
            {"", "coll_warm", Kind::Number, "0|1", "1", "collision warm start"},
            {"", "coll_threads", Kind::Number, "n", "1", "collision threads"},
            {"", "mt", Kind::Number, "0|1", "0", "multithreaded joint kinematics"},
            {"", "threads", Kind::Number, "n", "8", "its threads"},
        };
        const Spec SOLVER[] = {
            {"", "icf_miniter", Kind::Number, "n", "0", "ICF: smallest number of Newton steps"},
            {"", "icf_lowrank", Kind::Number, "0|1", "solver's", "ICF: low-rank Hessian updates"},
            {"", "rigid", Kind::Flag, "", "scene's", "NCP: rigid contact"},
            {"", "soft", Kind::Flag, "", "scene's", "NCP: compliant contact"},
            {"", "restitution", Kind::Number, "", "scene's", "NCP: coefficient of restitution"},
            {"", "ncproll", Kind::Flag, "", "scene's", "NCP: rolling and spinning friction cone"},
            {"", "ncp_eps", Kind::Number, "", "scene's", "ADMM: absolute and relative tolerance"},
            {"", "ncp_epsrel", Kind::Number, "", "scene's", "ADMM: relative tolerance"},
            {"", "ncp_iters", Kind::Number, "n", "scene's", "ADMM: iteration limit"},
            {"", "ncp_miniter", Kind::Number, "n", "1", "ADMM: smallest number of updates"},
            {"", "aa", Kind::Number, "n", "scene's", "ADMM: Anderson history"},
            {"", "ncp_polish", Kind::Number, "0|1", "1", "ADMM: active-set polishing"},
            {"", "polish_stable", Kind::Number, "n", "3", "ADMM: stable iterations before polishing"},
            {"", "ncp_rule", Kind::Choice, "osqp|spectral|constant", "osqp", "ADMM: penalty update rule"},
            {"", "ncp_rho0", Kind::Number, "", "0", "ADMM: initial penalty (0: spectral)"},
            {"", "ncp_rho_ratio", Kind::Number, "", "0", "ADMM: penalty change that refactors"},
            {"", "ncp_alpha", Kind::Number, "", "10", "ADMM: residual ratio that changes the penalty"},
            {"", "ncp_warm", Kind::Number, "0|1", "1", "ADMM: impulse warm start"},
            {"", "ncp_warmrho", Kind::Number, "0|1", "1", "ADMM: penalty warm start"},
        };
        const Spec VIEW[] = {
            {"", "window", Kind::Text, "w,h", "1280,800", "window size [pixels]"},
            {"", "light", Kind::Flag, "", "scene's", "light theme, white background"},
            {"", "light_dir", Kind::Text, "x,y,z", "camera", "light direction"},
            {"", "noshadow", Kind::Flag, "", "off", "no shadows"},
            {"", "nofloor", Kind::Flag, "", "off", "no ground floor"},
            {"", "floor_color", Kind::Choice, "grey|blue|gray|white", "scene's", "floor color: blue tiles, plain gray or white"},
            {"", "reflect", Kind::Number, "0..0.95", "scene's", "floor reflection"},
            {"", "noaxes", Kind::Flag, "", "off", "no world axes"},
            {"", "joints", Kind::Flag, "", "off", "joint symbols"},
            {"", "frames", Kind::Flag, "", "off", "local frames"},
            {"", "collision", Kind::Flag, "", "off", "collision geometry"},
            {"", "collision_links", Kind::Text, "p,..", "", "collision view of the links named <p>* only"},
            {"", "collision_at", Kind::Text, "t0,t1", "", "collision view for t0 <= t < t1"},
            {"", "nocontacts", Kind::Flag, "", "off", "no contact arrows"},
            {"", "arrow_scale", Kind::Number, "", "scene's", "contact arrow length scale"},
            {"", "contact_hold", Kind::Number, "s", "0.3 of wall time", "time an arrow stays after its contact [simulated]"},
            {"", "cable_width", Kind::Number, "px", "1.5", "cable line width"},
            {"", "stripe", Kind::Text, "deg", "90", "surface stripe on the soft links"},
            {"", "strain", Kind::Choice, "epsxx|gammaxy|gammaxz|xi1|xi2|xi3|xi4|xi5|xi6", "", "strain colors on the soft links"},
            {"", "strain_min", Kind::Number, "", "component's", "strain color range"},
            {"", "strain_max", Kind::Number, "", "component's", "strain color range"},
            {"", "cam", Kind::Text, "tx,ty,tz,dist,yaw,pitch[,fov]", "scene's", "camera (degrees)"},
            {"", "orbit", Kind::Number, "deg/s", "0", "with cam: yaw rate"},
            {"", "cam_vel", Kind::Text, "vx,vy[,vz]", "0", "with cam: target velocity"},
            {"", "cam_path", Kind::Text, "file", "", "camera keyframes: lines t tx ty tz dist yaw pitch fov"},
            {"", "record_fps", Kind::Positive, "n", "60", "recorded frames per simulated second"},
            {"", "snap", Kind::Text, "t1,t2,..", "", "save the 3D view at these times to recordings/ and exit"},
            {"", "snap_name", Kind::Text, "name", "scene", "file name of snap"},
            {"", "pull_at", Kind::Text, "x,y,dx,dy", "", "check: pull at this point of the 3D view (pixels) by dx,dy"},
            {"", "selftest", Kind::Flag, "", "off", "open every scene for 2 s and exit"},
        };

        template <size_t N> const Spec* find(const Spec (&specs)[N], const std::string& name, bool by_key)
        {
            for (const Spec& s : specs)
                if (name == (by_key ? s.key : s.flag)) return &s;
            return nullptr;
        }

        const Spec* find_key(const std::string& key)
        {
            for (const Spec* s : {find(OPTIONS, key, true), find(MODEL, key, true), find(SOLVER, key, true), find(VIEW, key, true)})
                if (s) return s;
            return nullptr;
        }

        void check_number(const std::string& name, const std::string& value, bool positive)
        {
            const double v = value.empty() ? std::nan("") : arg_num({{name, value}}, name, 0.0);
            if (std::isnan(v)) throw std::invalid_argument(name + ": a number is missing");
            if (positive && !(v > 0.0)) throw std::invalid_argument(name + ": must be positive, not " + value);
        }

        void check_value(const std::string& name, Kind kind, const char* allowed, const std::string& value)
        {
            if (kind == Kind::Number || kind == Kind::Positive) check_number(name, value, kind == Kind::Positive);
            if (kind == Kind::Choice)
            {
                std::stringstream ss(allowed);
                for (std::string choice; std::getline(ss, choice, '|');)
                    if (value == choice) return;
                throw std::invalid_argument(name + ": " + allowed + ", not '" + value + "'");
            }
        }

        // Sets a key given as --set key[=value]. The scene's own settings are checked once it is known.
        void set_key(SceneArgs& args, const std::string& key, const std::string& value)
        {
            if (const Spec* s = find_key(key)) check_value(key, s->kind, s->value, value);
            args[key] = value;
        }

        void print_spec(const Spec& s)
        {
            std::string name = *s.flag ? s.flag : s.key;
            if (*s.value) name += std::string(*s.flag ? " <" : "=<") + s.value + ">";
            std::printf("  %-38s %s", name.c_str(), s.help);
            if (*s.fallback) std::printf(" [%s]", s.fallback);
            std::printf("\n");
        }

        void print_scenes()
        {
            std::printf("scenes:\n");
            for (const SceneEntry& e : scene_registry()) std::printf("  %-24s %s\n", e.name.c_str(), e.description.c_str());
        }

        void print_help()
        {
            std::printf("usage: sorosimulate [scene | robot.urdf | file.world] [options]\n\n"
                        "Opens a built-in scene (default %s), a robot file or a world file. A file can also be\n"
                        "dropped on the window.\n\noptions [default]:\n", scene_registry().front().name.c_str());
            for (const Spec& s : OPTIONS) print_spec(s);
            std::printf("  %-38s %s\n  %-38s %s\n  %-38s %s\n  %-38s %s\n\n",
                        "--set <key=value>", "any other setting (repeatable)", "--list", "list the scenes",
                        "--help-advanced", "list the settings of --set", "--help", "this text");
            std::printf("in the window: Space run/pause, Right step, Backspace reset, - and = speed, R record, F1 help\n");
        }

        void print_advanced()
        {
            std::printf("settings, as --set key=value (flags: --set key) [default]\n");
            std::printf("\nmodel and contact:\n");
            for (const Spec& s : MODEL) print_spec(s);
            std::printf("\nsolvers:\n");
            for (const Spec& s : SOLVER) print_spec(s);
            std::printf("\nview and recording:\n");
            for (const Spec& s : VIEW) print_spec(s);
            for (const SceneEntry& e : scene_registry())
            {
                if (e.settings.empty()) continue;
                std::printf("\nscene %s:\n", e.name.c_str());
                for (const SceneSetting& s : e.settings)
                    std::printf("  %-38s %s%s\n", s.key.c_str(), s.help.c_str(),
                                s.fallback.empty() ? "" : (" [" + s.fallback + "]").c_str());
            }
        }

        bool looks_like_file(const std::string& a)
        {
            const fs::path p(a);
            const std::string ext = p.extension().string();
            return ext == ".urdf" || ext == ".world" || ext == ".sdf" || ext == ".xml" || a.find('/') != std::string::npos
                   || a.find('\\') != std::string::npos;
        }

        // Short forms: bare words and key=value.
        bool set_alias(SceneArgs& args, const std::string& a)
        {
            static const std::map<std::string, std::pair<const char*, const char*>> words = {
                {"nogui", {"headless", ""}},          {"icf", {"formulation", "compliant"}},
                {"ncp", {"formulation", "ncp"}},      {"imex", {"integrator", "imex"}},
                {"implicit", {"integrator", "implicit"}}};
            if (const auto it = words.find(a); it != words.end())
            {
                args[it->second.first] = it->second.second;
                return true;
            }
            const size_t eq = a.find('=');
            std::string key = a.substr(0, eq);
            const std::string value = eq == std::string::npos ? "" : a.substr(eq + 1);
            if (key == "floor" && eq != std::string::npos) key = "floor_color";
            bool known = false;
            if (const Spec* s = find_key(key)) known = eq != std::string::npos || s->kind == Kind::Flag || s->kind == Kind::Text;
            for (const SceneEntry& e : scene_registry())
                for (const SceneSetting& s : e.settings)
                    known = known || (s.key == key && (eq != std::string::npos || s.kind != SceneSetting::Kind::Number));
            if (known) set_key(args, key, value);
            return known;
        }
    } // namespace

    Command parse_options(int argc, char** argv, Options& options)
    {
        SceneArgs& args = options.args;
        std::string scene;
        for (int i = 1; i < argc; ++i)
        {
            std::string a = argv[i];
            const auto next = [&](const std::string& option) -> std::string
            {
                if (i + 1 >= argc) throw std::invalid_argument(option + ": a value is missing");
                return argv[++i];
            };
            if (a == "--help" || a == "-h" || a == "help") { print_help(); return Command::Exit; }
            if (a == "--help-advanced") { print_advanced(); return Command::Exit; }
            if (a == "--list" || a == "list") { print_scenes(); return Command::Exit; }
            if (a.rfind("--", 0) == 0)
            {
                const size_t eq = a.find('=');
                const std::string flag = a.substr(0, eq);
                if (flag == "--set")
                {
                    const std::string setting = eq != std::string::npos ? a.substr(eq + 1) : next(flag);
                    const size_t e = setting.find('=');
                    set_key(args, setting.substr(0, e), e == std::string::npos ? "" : setting.substr(e + 1));
                    continue;
                }
                const Spec* s = find(OPTIONS, flag, false);
                if (!s) throw std::invalid_argument("unknown option " + flag + " (see --help)");
                if (s->kind == Kind::Flag)
                {
                    if (eq != std::string::npos) throw std::invalid_argument(flag + " takes no value");
                    args[s->key] = "";
                    continue;
                }
                const std::string value = eq != std::string::npos ? a.substr(eq + 1) : next(flag);
                check_value(flag, s->kind, s->value, value);
                args[s->key] = value;
                continue;
            }
            if (a.rfind("-", 0) == 0 && a.size() > 1) throw std::invalid_argument("unknown option " + a + " (see --help)");

            const auto& reg = scene_registry();
            const bool is_scene = std::any_of(reg.begin(), reg.end(), [&](const SceneEntry& e) { return e.name == a; });
            if (!is_scene && !looks_like_file(a) && set_alias(args, a)) continue;
            if (!is_scene && a.find('=') != std::string::npos) throw std::invalid_argument("unknown setting " + a + " (see --help-advanced)");
            if (!scene.empty()) throw std::invalid_argument("two scenes given: " + scene + " and " + a);
            scene = a;
        }

        // The scene.
        options.scene = scene_registry().front();
        if (looks_like_file(scene))
        {
            if (!fs::is_regular_file(scene)) throw std::invalid_argument("no such file: " + scene);
            options.scene = file_scene(scene);
        }
        else if (!scene.empty())
        {
            bool found = false;
            for (const SceneEntry& e : scene_registry())
                if (e.name == scene) { options.scene = e; found = true; }
            if (!found)
                std::cerr << "warning: no scene named " << scene << ": opening " << options.scene.name << " (--list shows the scenes)\n";
        }

        // Settings nobody reads are errors.
        for (const auto& [key, value] : args)
        {
            if (find_key(key)) continue;
            const auto& settings = options.scene.settings;
            const auto it = std::find_if(settings.begin(), settings.end(), [&name = key](const SceneSetting& s) { return s.key == name; });
            if (it == settings.end())
                throw std::invalid_argument("unknown setting " + key + " for " + options.scene.name + " (see --help-advanced)");
            if (it->kind == SceneSetting::Kind::Number) check_number(key, value, false);
        }
        if (const std::string s = arg_text(args, "solver"); !s.empty())
        {
            const std::string f = arg_text(args, "formulation", s == "icf" ? "compliant" : "ncp");
            if ((s == "icf") != (f == "compliant"))
                throw std::invalid_argument("--solver " + s + " does not solve the " + f + " formulation (icf: compliant, admm: ncp)");
            args["formulation"] = f;
        }
        if (const std::string s = arg_text(args, "speed"); !s.empty() && s != "max") check_number("--speed", s, true);

        if (arg_flag(args, "equilibrium")) return Command::Equilibrium;
        return arg_flag(args, "headless") ? Command::Headless : Command::Run;
    }
}
