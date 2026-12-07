#include "sorosimpp/parsing/PackageMap.hpp"

#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/xml_parser.hpp>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace std;

namespace sorosimpp
{
    namespace
    {
        // The <name> in a folder's package.xml; empty without a readable one.
        std::string package_name(const std::filesystem::path& folder)
        {
            std::ifstream in(folder / "package.xml");
            if (!in) return {};
            try
            {
                boost::property_tree::ptree document;
                boost::property_tree::read_xml(in, document, boost::property_tree::xml_parser::trim_whitespace);
                return document.get<std::string>("package.name", "");
            }
            catch (const boost::property_tree::ptree_error&)
            {
                return {};
            }
        }
    }

    std::filesystem::path resolve_resource(const std::string& uri, const std::filesystem::path& base,
                                          const std::vector<std::filesystem::path>& package_dirs)
    {
        auto existing = [](const std::filesystem::path& file)
        { return std::filesystem::is_regular_file(file) ? file : std::filesystem::path(); };
        if (uri.rfind("package://", 0) == 0)
        {
            for (const auto& dir : package_dirs)
                if (auto file = existing(dir / uri.substr(10)); !file.empty()) return file;

            // The package `base` is in, whatever its folder is called, or one next to it.
            const std::string path = uri.substr(10), name = path.substr(0, path.find('/'));
            if (name.size() + 1 >= path.size()) return {};
            std::filesystem::path dir = std::filesystem::absolute(base.empty() ? "." : base).lexically_normal();
            while (true)
            {
                if (auto file = existing(dir / path); !file.empty()) return file;
                if (package_name(dir) == name)
                    if (auto file = existing(dir / path.substr(name.size() + 1)); !file.empty()) return file;
                if (dir == dir.parent_path()) return {};
                dir = dir.parent_path();
            }
        }
        if (uri.rfind("file://", 0) == 0) return existing(uri.substr(7));
        if (uri.find("://") != std::string::npos)
            throw std::runtime_error("Unsupported resource URI: " + uri);
        return existing(base / uri);
    }

    std::vector<RobotPackage> load_robot_packages(const std::filesystem::path& file)
    {
        boost::property_tree::ptree document;
        try
        {
            boost::property_tree::read_xml(file.string(), document);
        }
        catch (const std::exception& e)
        {
            throw std::runtime_error("Cannot read robot package list " + file.string() + ": " + e.what());
        }
        std::vector<RobotPackage> packages;
        for (const auto& [tag, node] : document.get_child("packages"))
        {
            if (tag != "package") continue;
            RobotPackage p;
            p.name = node.get<std::string>("<xmlattr>.name");
            p.title = node.get<std::string>("<xmlattr>.title", p.name);
            p.repository = node.get<std::string>("<xmlattr>.repository");
            p.path = node.get<std::string>("<xmlattr>.path");
            p.license = node.get<std::string>("<xmlattr>.license", "license not stated");
            p.size = node.get<std::string>("<xmlattr>.size", "");
            // These reach a git command line: no quoting or shell characters.
            for (const std::string* field : {&p.name, &p.repository, &p.path})
                if (field->empty() || field->find_first_of("\"'`$;&|<>\n\r") != std::string::npos)
                    throw std::runtime_error("Robot package list " + file.string() + ": invalid entry " + p.name);
            packages.push_back(p);
        }
        return packages;
    }

    const RobotPackage& find_robot_package(const std::vector<RobotPackage>& packages, const std::string& name)
    {
        for (const RobotPackage& p : packages)
            if (p.name == name) return p;
        throw std::runtime_error("Unknown robot package: " + name);
    }

    std::filesystem::path asset_cache_dir()
    {
        namespace fs = std::filesystem;
        auto env = [](const char* name) -> std::string
        {
            const char* value = std::getenv(name);
            return value ? value : "";
        };
#ifdef _WIN32
        if (const std::string local = env("LOCALAPPDATA"); !local.empty())
            return fs::path(local) / "sorosimpp" / "assets";
#else
        if (const std::string xdg = env("XDG_CACHE_HOME"); !xdg.empty())
            return fs::path(xdg) / "sorosimpp" / "assets";
        if (const std::string home = env("HOME"); !home.empty())
            return fs::path(home) / ".cache" / "sorosimpp" / "assets";
#endif
        return fs::temp_directory_path() / "sorosimpp" / "assets";
    }

    bool has_robot_package(const RobotPackage& package)
    {
        return std::filesystem::is_directory(asset_cache_dir() / package.name);
    }

    std::filesystem::path robot_package(const RobotPackage& p, bool download)
    {
        namespace fs = std::filesystem;
        const RobotPackage* package = &p;
        const std::string& name = p.name;
        const fs::path root = asset_cache_dir();
        if (fs::is_directory(root / name)) return root;
        if (!download)
            throw std::runtime_error("Robot package " + name + " is not in " + root.string()
                                     + "; it is downloaded on first use (" + package->repository + ", "
                                     + package->license + ", needs git)");

        // Sparse clone of just the package directory, then copy it into the cache.
        const fs::path tmp = fs::temp_directory_path() / ("sorosimpp_fetch_" + name);
        std::error_code ec;
        fs::remove_all(tmp, ec);
        std::cout << "Downloading " << name << " from " << package->repository << " ..." << std::endl;
        const std::string clone = "git clone --depth 1 --filter=blob:none --sparse \"" + package->repository
                                + "\" \"" + tmp.string() + "\"";
        const std::string sparse = "git -C \"" + tmp.string() + "\" sparse-checkout set \"" + package->path + "\"";
        if (std::system(clone.c_str()) != 0 || std::system(sparse.c_str()) != 0 || !fs::is_directory(tmp / package->path))
            throw std::runtime_error("Downloading " + name + " failed (is git installed and the host reachable?)");
        fs::create_directories(root);
        fs::copy(tmp / package->path, root / name, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
        fs::remove_all(tmp, ec); // best effort: git's read-only pack files may stay behind
        std::cout << "Installed " << (root / name).string() << std::endl;
        return root;
    }

} // namespace sorosimpp
