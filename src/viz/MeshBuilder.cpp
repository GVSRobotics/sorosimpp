#include "sorosimpp/viz/MeshBuilder.hpp"

#include <glad/glad.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    // ---------------------------------------------------------------- TubeMesh

    void TubeMesh::init(int n_rings, int n_per_ring, const std::array<double, 3>& color_RGB, bool flat_shaded)
    {
        if (n_rings < 2 || n_per_ring < 3)
            throw invalid_argument("TubeMesh::init: n_rings must be >= 2 and n_per_ring >= 3.");

        release();
        n_rings_ = n_rings;
        n_per_ring_ = n_per_ring;
        flat_shaded_ = flat_shaded;
        color_ = {static_cast<float>(color_RGB[0]), static_cast<float>(color_RGB[1]), static_cast<float>(color_RGB[2])};

        vector<unsigned int> indices;

        if (!flat_shaded_)
        {
            // Side-wall faces share their ring vertices; the caps have their own, so that their flat
            // normals do not blend into the wall.
            const int n_side_verts = n_rings_ * n_per_ring_;
            const int start_cap_center = n_side_verts;
            const int start_cap_ring0 = n_side_verts + 1;           // + j
            const int end_cap_center = n_side_verts + n_per_ring_ + 1;
            const int end_cap_ring0 = n_side_verts + n_per_ring_ + 2; // + j
            n_verts_ = n_side_verts + 2 * (n_per_ring_ + 1);

            indices.reserve(static_cast<size_t>((n_rings_ - 1)) * n_per_ring_ * 6 + static_cast<size_t>(n_per_ring_) * 6);
            for (int k = 0; k < n_rings_ - 1; ++k)
            {
                for (int j = 0; j < n_per_ring_; ++j)
                {
                    const int j1 = (j + 1) % n_per_ring_;
                    const unsigned int a = static_cast<unsigned int>(k * n_per_ring_ + j);
                    const unsigned int b = static_cast<unsigned int>(k * n_per_ring_ + j1);
                    const unsigned int c = static_cast<unsigned int>((k + 1) * n_per_ring_ + j);
                    const unsigned int d = static_cast<unsigned int>((k + 1) * n_per_ring_ + j1);
                    indices.insert(indices.end(), {a, b, c, b, d, c});
                }
            }
            for (int j = 0; j < n_per_ring_; ++j) // start cap fan
            {
                const int j1 = (j + 1) % n_per_ring_;
                indices.insert(indices.end(), {static_cast<unsigned int>(start_cap_center),
                                               static_cast<unsigned int>(start_cap_ring0 + j1),
                                               static_cast<unsigned int>(start_cap_ring0 + j)});
            }
            for (int j = 0; j < n_per_ring_; ++j) // end cap fan
            {
                const int j1 = (j + 1) % n_per_ring_;
                indices.insert(indices.end(), {static_cast<unsigned int>(end_cap_center),
                                               static_cast<unsigned int>(end_cap_ring0 + j),
                                               static_cast<unsigned int>(end_cap_ring0 + j1)});
            }
        }
        else
        {
            // Each side face gets its own 4 dedicated corners (no sharing
            // with its neighbors), so its flat normal can't blend into
            // theirs; each cap gets its own dedicated ring + center too, so
            // the cap's axial normal doesn't blend with the side walls'.
            const int n_side_verts = (n_rings_ - 1) * n_per_ring_ * 4;
            const int start_cap_center = n_side_verts;
            const int start_cap_ring0 = n_side_verts + 1;         // + j, j in [0,n_per_ring)
            const int end_cap_center = n_side_verts + n_per_ring_ + 1;
            const int end_cap_ring0 = n_side_verts + n_per_ring_ + 2; // + j
            n_verts_ = n_side_verts + 2 * (n_per_ring_ + 1);

            indices.reserve(static_cast<size_t>(n_side_verts) * 6 / 4 + static_cast<size_t>(n_per_ring_) * 6);
            for (int k = 0; k < n_rings_ - 1; ++k)
                for (int j = 0; j < n_per_ring_; ++j)
                {
                    const unsigned int base = static_cast<unsigned int>(side_face_base(k, j));
                    indices.insert(indices.end(), {base, base + 1, base + 2, base + 1, base + 3, base + 2});
                }
            for (int j = 0; j < n_per_ring_; ++j) // start cap fan
            {
                const int j1 = (j + 1) % n_per_ring_;
                indices.insert(indices.end(), {static_cast<unsigned int>(start_cap_center),
                                               static_cast<unsigned int>(start_cap_ring0 + j1),
                                               static_cast<unsigned int>(start_cap_ring0 + j)});
            }
            for (int j = 0; j < n_per_ring_; ++j) // end cap fan
            {
                const int j1 = (j + 1) % n_per_ring_;
                indices.insert(indices.end(), {static_cast<unsigned int>(end_cap_center),
                                               static_cast<unsigned int>(end_cap_ring0 + j),
                                               static_cast<unsigned int>(end_cap_ring0 + j1)});
            }
        }
        n_indices_ = static_cast<int>(indices.size());

        pos_stage_.assign(static_cast<size_t>(n_verts_) * 3, 0.0f);
        normal_stage_.assign(static_cast<size_t>(n_verts_) * 3, 0.0f);
        color_stage_.assign(static_cast<size_t>(n_verts_) * 3, 0.0f);
        for (int v = 0; v < n_verts_; ++v)
        {
            color_stage_[static_cast<size_t>(v) * 3 + 0] = color_[0];
            color_stage_[static_cast<size_t>(v) * 3 + 1] = color_[1];
            color_stage_[static_cast<size_t>(v) * 3 + 2] = color_[2];
        }

        glGenVertexArrays(1, &vao_);
        glBindVertexArray(vao_);

        glGenBuffers(1, &vbo_pos_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_pos_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<long long>(pos_stage_.size() * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

        glGenBuffers(1, &vbo_normal_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_normal_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<long long>(normal_stage_.size() * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

        glGenBuffers(1, &vbo_color_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_color_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<long long>(color_stage_.size() * sizeof(float)), color_stage_.data(), GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

        glGenBuffers(1, &ebo_);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<long long>(indices.size() * sizeof(unsigned int)), indices.data(), GL_STATIC_DRAW);

        glBindVertexArray(0);
    }

    void TubeMesh::update(const vector<vector<Vector3d>>& rings)
    {
        if (static_cast<int>(rings.size()) != n_rings_)
            throw invalid_argument("TubeMesh::update: rings.size() must equal n_rings.");

        vector<Vector3d> centroid(static_cast<size_t>(n_rings_), Vector3d::Zero());
        for (int k = 0; k < n_rings_; ++k)
        {
            if (static_cast<int>(rings[k].size()) != n_per_ring_)
                throw invalid_argument("TubeMesh::update: every ring must have n_per_ring points.");
            for (int j = 0; j < n_per_ring_; ++j)
                centroid[static_cast<size_t>(k)] += rings[k][j];
            centroid[static_cast<size_t>(k)] /= static_cast<double>(n_per_ring_);
        }
        auto set_pos = [&](int vert_idx, const Vector3d& p)
        {
            pos_stage_[static_cast<size_t>(vert_idx) * 3 + 0] = static_cast<float>(p.x());
            pos_stage_[static_cast<size_t>(vert_idx) * 3 + 1] = static_cast<float>(p.y());
            pos_stage_[static_cast<size_t>(vert_idx) * 3 + 2] = static_cast<float>(p.z());
        };
        auto set_normal = [&](int vert_idx, const Vector3d& n)
        {
            normal_stage_[static_cast<size_t>(vert_idx) * 3 + 0] = static_cast<float>(n.x());
            normal_stage_[static_cast<size_t>(vert_idx) * 3 + 1] = static_cast<float>(n.y());
            normal_stage_[static_cast<size_t>(vert_idx) * 3 + 2] = static_cast<float>(n.z());
        };
        // Cap normals: analytically axial (pointing away from the tube
        // body), independent of the fan triangles' winding.
        const Vector3d start_dir = (centroid[0] - centroid[1]).squaredNorm() > 1e-20
                                       ? (centroid[0] - centroid[1]).normalized() : Vector3d(-1.0, 0.0, 0.0);
        const Vector3d end_dir = (centroid.back() - centroid[centroid.size() - 2]).squaredNorm() > 1e-20
                                     ? (centroid.back() - centroid[centroid.size() - 2]).normalized() : Vector3d(1.0, 0.0, 0.0);

        if (!flat_shaded_)
        {
            const int n_side_verts = n_rings_ * n_per_ring_;
            const int start_cap_center = n_side_verts;
            const int start_cap_ring0 = n_side_verts + 1;
            const int end_cap_center = n_side_verts + n_per_ring_ + 1;
            const int end_cap_ring0 = n_side_verts + n_per_ring_ + 2;

            for (int k = 0; k < n_rings_; ++k)
                for (int j = 0; j < n_per_ring_; ++j)
                    set_pos(k * n_per_ring_ + j, rings[k][j]);

            fill(normal_stage_.begin(), normal_stage_.end(), 0.0f);
            auto pos_of = [&](int v) { return Vector3d(pos_stage_[static_cast<size_t>(v) * 3], pos_stage_[static_cast<size_t>(v) * 3 + 1], pos_stage_[static_cast<size_t>(v) * 3 + 2]); };
            auto add_face = [&](int ia, int ib, int ic)
            {
                const Vector3d n = (pos_of(ib) - pos_of(ia)).cross(pos_of(ic) - pos_of(ia));
                for (int v : {ia, ib, ic})
                {
                    normal_stage_[static_cast<size_t>(v) * 3 + 0] += static_cast<float>(n.x());
                    normal_stage_[static_cast<size_t>(v) * 3 + 1] += static_cast<float>(n.y());
                    normal_stage_[static_cast<size_t>(v) * 3 + 2] += static_cast<float>(n.z());
                }
            };
            for (int k = 0; k < n_rings_ - 1; ++k)
                for (int j = 0; j < n_per_ring_; ++j)
                {
                    const int j1 = (j + 1) % n_per_ring_;
                    const int a = k * n_per_ring_ + j, b = k * n_per_ring_ + j1;
                    const int c = (k + 1) * n_per_ring_ + j, d = (k + 1) * n_per_ring_ + j1;
                    add_face(a, b, c);
                    add_face(b, d, c);
                }

            // Normalize + flip outward (self-corrects any winding-order sign
            // mistake above -- cheap and robust for a visualization tool where
            // getting the analytic winding right by inspection is error-prone).
            for (int k = 0; k < n_rings_; ++k)
                for (int j = 0; j < n_per_ring_; ++j)
                {
                    const int v = k * n_per_ring_ + j;
                    Vector3d n(normal_stage_[static_cast<size_t>(v) * 3], normal_stage_[static_cast<size_t>(v) * 3 + 1], normal_stage_[static_cast<size_t>(v) * 3 + 2]);
                    n = (n.squaredNorm() < 1e-20) ? Vector3d(1.0, 0.0, 0.0) : n.normalized();
                    if (n.dot(pos_of(v) - centroid[static_cast<size_t>(k)]) < 0.0) n = -n;
                    set_normal(v, n);
                }

            // Dedicated cap vertices (see init()): same physical positions
            // as ring 0 / ring n_rings_-1, but their own copies so their
            // normal is uniformly axial, never blended with the side
            // wall's radial one.
            set_pos(start_cap_center, centroid.front());
            set_normal(start_cap_center, start_dir);
            set_pos(end_cap_center, centroid.back());
            set_normal(end_cap_center, end_dir);
            for (int j = 0; j < n_per_ring_; ++j)
            {
                set_pos(start_cap_ring0 + j, rings.front()[j]);
                set_normal(start_cap_ring0 + j, start_dir);
                set_pos(end_cap_ring0 + j, rings.back()[j]);
                set_normal(end_cap_ring0 + j, end_dir);
            }
        }
        else
        {
            // Flat-shaded layout (see init()): every face -- side quad or
            // cap fan -- writes its own dedicated, non-shared vertices, so
            // no normal ever blends across a real edge.
            const int n_side_verts = (n_rings_ - 1) * n_per_ring_ * 4;
            const int start_cap_center = n_side_verts;
            const int start_cap_ring0 = n_side_verts + 1;
            const int end_cap_center = n_side_verts + n_per_ring_ + 1;
            const int end_cap_ring0 = n_side_verts + n_per_ring_ + 2;

            for (int k = 0; k < n_rings_ - 1; ++k)
                for (int j = 0; j < n_per_ring_; ++j)
                {
                    const int j1 = (j + 1) % n_per_ring_;
                    const Vector3d& pa = rings[k][j];
                    const Vector3d& pb = rings[k][j1];
                    const Vector3d& pc = rings[k + 1][j];
                    const Vector3d& pd = rings[k + 1][j1];
                    const int base = side_face_base(k, j);
                    set_pos(base + 0, pa); set_pos(base + 1, pb); set_pos(base + 2, pc); set_pos(base + 3, pd);

                    Vector3d n = (pb - pa).cross(pc - pa);
                    n = (n.squaredNorm() < 1e-20) ? Vector3d(1.0, 0.0, 0.0) : n.normalized();
                    const Vector3d face_mid = 0.25 * (pa + pb + pc + pd);
                    const Vector3d ring_mid = 0.5 * (centroid[static_cast<size_t>(k)] + centroid[static_cast<size_t>(k + 1)]);
                    if (n.dot(face_mid - ring_mid) < 0.0) n = -n;
                    for (int v : {base, base + 1, base + 2, base + 3}) set_normal(v, n);
                }

            set_pos(start_cap_center, centroid.front());
            set_pos(end_cap_center, centroid.back());
            set_normal(start_cap_center, start_dir);
            set_normal(end_cap_center, end_dir);
            for (int j = 0; j < n_per_ring_; ++j)
            {
                set_pos(start_cap_ring0 + j, rings.front()[j]);
                set_normal(start_cap_ring0 + j, start_dir);
                set_pos(end_cap_ring0 + j, rings.back()[j]);
                set_normal(end_cap_ring0 + j, end_dir);
            }
        }

        glBindBuffer(GL_ARRAY_BUFFER, vbo_pos_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<long long>(pos_stage_.size() * sizeof(float)), pos_stage_.data());
        glBindBuffer(GL_ARRAY_BUFFER, vbo_normal_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<long long>(normal_stage_.size() * sizeof(float)), normal_stage_.data());
    }

    void TubeMesh::set_colors(const vector<vector<std::array<float, 3>>>& ring_colors)
    {
        if (static_cast<int>(ring_colors.size()) != n_rings_)
            throw invalid_argument("TubeMesh::set_colors: ring_colors.size() must equal n_rings.");

        auto set_color3 = [&](int vert_idx, const std::array<float, 3>& c)
        {
            const size_t idx = static_cast<size_t>(vert_idx) * 3;
            color_stage_[idx + 0] = c[0];
            color_stage_[idx + 1] = c[1];
            color_stage_[idx + 2] = c[2];
        };
        // Same vertex layouts as init(): shared ring vertices (smooth), or
        // four dedicated corners per side face (flat-shaded).
        const int n_side_verts = flat_shaded_ ? (n_rings_ - 1) * n_per_ring_ * 4 : n_rings_ * n_per_ring_;
        const int start_cap_center = n_side_verts;
        const int start_cap_ring0 = n_side_verts + 1;
        const int end_cap_center = n_side_verts + n_per_ring_ + 1;
        const int end_cap_ring0 = n_side_verts + n_per_ring_ + 2;

        std::array<double, 3> start_avg{0.0, 0.0, 0.0}, end_avg{0.0, 0.0, 0.0};
        for (int k = 0; k < n_rings_; ++k)
        {
            if (static_cast<int>(ring_colors[static_cast<size_t>(k)].size()) != n_per_ring_)
                throw invalid_argument("TubeMesh::set_colors: every ring must have n_per_ring colors.");
            for (int j = 0; j < n_per_ring_; ++j)
            {
                const std::array<float, 3>& c = ring_colors[static_cast<size_t>(k)][static_cast<size_t>(j)];
                if (!flat_shaded_)
                    set_color3(k * n_per_ring_ + j, c);
                else
                {
                    // Ring k corner j belongs to faces (k, j) and (k, j-1) as
                    // their ring-k corners, and to (k-1, j), (k-1, j-1) as their ring-(k+1) corners.
                    const int jm = (j + n_per_ring_ - 1) % n_per_ring_;
                    if (k < n_rings_ - 1)
                    {
                        set_color3(side_face_base(k, j) + 0, c);
                        set_color3(side_face_base(k, jm) + 1, c);
                    }
                    if (k > 0)
                    {
                        set_color3(side_face_base(k - 1, j) + 2, c);
                        set_color3(side_face_base(k - 1, jm) + 3, c);
                    }
                }
                // The dedicated cap-ring vertices (see init()/update()) sit
                // at the same physical point as ring 0 / ring n_rings_-1 --
                // give them the same color so a colormap doesn't visibly
                // seam at the cap boundary.
                if (k == 0) { set_color3(start_cap_ring0 + j, c); for (int i = 0; i < 3; ++i) start_avg[static_cast<size_t>(i)] += c[static_cast<size_t>(i)]; }
                if (k == n_rings_ - 1) { set_color3(end_cap_ring0 + j, c); for (int i = 0; i < 3; ++i) end_avg[static_cast<size_t>(i)] += c[static_cast<size_t>(i)]; }
            }
        }
        for (int i = 0; i < 3; ++i)
        {
            color_stage_[static_cast<size_t>(start_cap_center) * 3 + static_cast<size_t>(i)] = static_cast<float>(start_avg[static_cast<size_t>(i)] / n_per_ring_);
            color_stage_[static_cast<size_t>(end_cap_center) * 3 + static_cast<size_t>(i)] = static_cast<float>(end_avg[static_cast<size_t>(i)] / n_per_ring_);
        }

        glBindBuffer(GL_ARRAY_BUFFER, vbo_color_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<long long>(color_stage_.size() * sizeof(float)), color_stage_.data());
    }

    void TubeMesh::reset_colors()
    {
        for (int v = 0; v < n_verts_; ++v)
        {
            color_stage_[static_cast<size_t>(v) * 3 + 0] = color_[0];
            color_stage_[static_cast<size_t>(v) * 3 + 1] = color_[1];
            color_stage_[static_cast<size_t>(v) * 3 + 2] = color_[2];
        }
        glBindBuffer(GL_ARRAY_BUFFER, vbo_color_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<long long>(color_stage_.size() * sizeof(float)), color_stage_.data());
    }

    void TubeMesh::draw() const
    {
        if (vao_ == 0) return;
        glBindVertexArray(vao_);
        glDrawElements(GL_TRIANGLES, n_indices_, GL_UNSIGNED_INT, nullptr);
    }

    void TubeMesh::release()
    {
        if (ebo_) glDeleteBuffers(1, &ebo_);
        if (vbo_color_) glDeleteBuffers(1, &vbo_color_);
        if (vbo_normal_) glDeleteBuffers(1, &vbo_normal_);
        if (vbo_pos_) glDeleteBuffers(1, &vbo_pos_);
        if (vao_) glDeleteVertexArrays(1, &vao_);
        vao_ = vbo_pos_ = vbo_normal_ = vbo_color_ = ebo_ = 0;
        n_rings_ = n_per_ring_ = n_verts_ = n_indices_ = 0;
        flat_shaded_ = false;
    }

    TubeMesh::~TubeMesh() { release(); }

    TubeMesh::TubeMesh(TubeMesh&& other) noexcept
        : vao_(other.vao_), vbo_pos_(other.vbo_pos_), vbo_normal_(other.vbo_normal_), vbo_color_(other.vbo_color_), ebo_(other.ebo_),
          n_rings_(other.n_rings_), n_per_ring_(other.n_per_ring_), n_verts_(other.n_verts_), n_indices_(other.n_indices_),
          flat_shaded_(other.flat_shaded_),
          color_(other.color_), alpha_(other.alpha_), pos_stage_(std::move(other.pos_stage_)),
          normal_stage_(std::move(other.normal_stage_)), color_stage_(std::move(other.color_stage_))
    {
        other.vao_ = other.vbo_pos_ = other.vbo_normal_ = other.vbo_color_ = other.ebo_ = 0;
        other.n_rings_ = other.n_per_ring_ = other.n_verts_ = other.n_indices_ = 0;
        other.flat_shaded_ = false;
    }

    TubeMesh& TubeMesh::operator=(TubeMesh&& other) noexcept
    {
        if (this != &other)
        {
            release();
            vao_ = other.vao_; vbo_pos_ = other.vbo_pos_; vbo_normal_ = other.vbo_normal_; vbo_color_ = other.vbo_color_; ebo_ = other.ebo_;
            n_rings_ = other.n_rings_; n_per_ring_ = other.n_per_ring_; n_verts_ = other.n_verts_; n_indices_ = other.n_indices_;
            flat_shaded_ = other.flat_shaded_;
            color_ = other.color_;
            alpha_ = other.alpha_;
            pos_stage_ = std::move(other.pos_stage_);
            normal_stage_ = std::move(other.normal_stage_);
            color_stage_ = std::move(other.color_stage_);
            other.vao_ = other.vbo_pos_ = other.vbo_normal_ = other.vbo_color_ = other.ebo_ = 0;
            other.n_rings_ = other.n_per_ring_ = other.n_verts_ = other.n_indices_ = 0;
            other.flat_shaded_ = false;
        }
        return *this;
    }

    // ---------------------------------------------------------------- TriMesh

    void TriMesh::init(const TriangleMesh& mesh, const std::array<double, 3>& color_RGB)
    {
        release();
        color_ = {static_cast<float>(color_RGB[0]), static_cast<float>(color_RGB[1]), static_cast<float>(color_RGB[2])};

        n_verts_ = static_cast<int>(mesh.triangles.size()) * 3;
        local_pos_.resize(static_cast<size_t>(n_verts_));
        local_normal_.resize(static_cast<size_t>(n_verts_));

        for (size_t t = 0; t < mesh.triangles.size(); ++t)
        {
            const std::array<int, 3>& tri = mesh.triangles[t];
            const Vector3f& a = mesh.vertices[static_cast<size_t>(tri[0])];
            const Vector3f& b = mesh.vertices[static_cast<size_t>(tri[1])];
            const Vector3f& c = mesh.vertices[static_cast<size_t>(tri[2])];
            Vector3f n = (b - a).cross(c - a);
            const float len = n.norm();
            n = (len > 1e-12f) ? (n / len) : Vector3f(1.0f, 0.0f, 0.0f);

            const size_t base = t * 3;
            local_pos_[base + 0] = a; local_pos_[base + 1] = b; local_pos_[base + 2] = c;
            local_normal_[base + 0] = local_normal_[base + 1] = local_normal_[base + 2] = n;
        }

        pos_stage_.assign(static_cast<size_t>(n_verts_) * 3, 0.0f);
        normal_stage_.assign(static_cast<size_t>(n_verts_) * 3, 0.0f);

        glGenVertexArrays(1, &vao_);
        glBindVertexArray(vao_);

        glGenBuffers(1, &vbo_pos_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_pos_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<long long>(pos_stage_.size() * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

        glGenBuffers(1, &vbo_normal_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_normal_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<long long>(normal_stage_.size() * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

        glBindVertexArray(0);
    }

    void TriMesh::update(const Matrix4d& world)
    {
        const Matrix3d R = world.block<3, 3>(0, 0);
        const Vector3d t = world.block<3, 1>(0, 3);
        for (int v = 0; v < n_verts_; ++v)
        {
            const Vector3d p = R * local_pos_[static_cast<size_t>(v)].cast<double>() + t;
            const Vector3d n = R * local_normal_[static_cast<size_t>(v)].cast<double>();
            pos_stage_[static_cast<size_t>(v) * 3 + 0] = static_cast<float>(p.x());
            pos_stage_[static_cast<size_t>(v) * 3 + 1] = static_cast<float>(p.y());
            pos_stage_[static_cast<size_t>(v) * 3 + 2] = static_cast<float>(p.z());
            normal_stage_[static_cast<size_t>(v) * 3 + 0] = static_cast<float>(n.x());
            normal_stage_[static_cast<size_t>(v) * 3 + 1] = static_cast<float>(n.y());
            normal_stage_[static_cast<size_t>(v) * 3 + 2] = static_cast<float>(n.z());
        }

        glBindBuffer(GL_ARRAY_BUFFER, vbo_pos_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<long long>(pos_stage_.size() * sizeof(float)), pos_stage_.data());
        glBindBuffer(GL_ARRAY_BUFFER, vbo_normal_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<long long>(normal_stage_.size() * sizeof(float)), normal_stage_.data());
    }

    void TriMesh::draw() const
    {
        if (vao_ == 0) return;
        glBindVertexArray(vao_);
        glDrawArrays(GL_TRIANGLES, 0, n_verts_);
    }

    void TriMesh::release()
    {
        if (vbo_normal_) glDeleteBuffers(1, &vbo_normal_);
        if (vbo_pos_) glDeleteBuffers(1, &vbo_pos_);
        if (vao_) glDeleteVertexArrays(1, &vao_);
        vao_ = vbo_pos_ = vbo_normal_ = 0;
        n_verts_ = 0;
    }

    TriMesh::~TriMesh() { release(); }

    TriMesh::TriMesh(TriMesh&& other) noexcept
        : vao_(other.vao_), vbo_pos_(other.vbo_pos_), vbo_normal_(other.vbo_normal_), n_verts_(other.n_verts_),
          color_(other.color_), local_pos_(std::move(other.local_pos_)), local_normal_(std::move(other.local_normal_)),
          pos_stage_(std::move(other.pos_stage_)), normal_stage_(std::move(other.normal_stage_))
    {
        other.vao_ = other.vbo_pos_ = other.vbo_normal_ = 0;
        other.n_verts_ = 0;
    }

    TriMesh& TriMesh::operator=(TriMesh&& other) noexcept
    {
        if (this != &other)
        {
            release();
            vao_ = other.vao_; vbo_pos_ = other.vbo_pos_; vbo_normal_ = other.vbo_normal_; n_verts_ = other.n_verts_;
            color_ = other.color_;
            local_pos_ = std::move(other.local_pos_);
            local_normal_ = std::move(other.local_normal_);
            pos_stage_ = std::move(other.pos_stage_);
            normal_stage_ = std::move(other.normal_stage_);
            other.vao_ = other.vbo_pos_ = other.vbo_normal_ = 0;
            other.n_verts_ = 0;
        }
        return *this;
    }

    // ---------------------------------------------------------------- ConeMesh

    void ConeMesh::init(int segments)
    {
        if (segments < 3)
            throw invalid_argument("ConeMesh::init: segments must be >= 3.");

        release();
        segments_ = segments;
        n_verts_ = segments_ * 3 * 2; // side triangles + base-fan triangles, 3 verts each, flat-shaded

        pos_stage_.assign(static_cast<size_t>(n_verts_) * 3, 0.0f);
        normal_stage_.assign(static_cast<size_t>(n_verts_) * 3, 0.0f);

        glGenVertexArrays(1, &vao_);
        glBindVertexArray(vao_);

        glGenBuffers(1, &vbo_pos_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_pos_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<long long>(pos_stage_.size() * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

        glGenBuffers(1, &vbo_normal_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_normal_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<long long>(normal_stage_.size() * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

        glBindVertexArray(0);
    }

    void ConeMesh::update(const Vector3d& apex, const Vector3d& axis, double length, double radius)
    {
        const double axis_len = axis.norm();
        if (axis_len < 1e-9 || length < 1e-9 || radius < 1e-12)
        {
            std::fill(pos_stage_.begin(), pos_stage_.end(), 0.0f);
            for (int v = 0; v < n_verts_; ++v)
            {
                pos_stage_[static_cast<size_t>(v) * 3 + 0] = static_cast<float>(apex.x());
                pos_stage_[static_cast<size_t>(v) * 3 + 1] = static_cast<float>(apex.y());
                pos_stage_[static_cast<size_t>(v) * 3 + 2] = static_cast<float>(apex.z());
            }
        }
        else
        {
            const Vector3d d = axis / axis_len;
            const Vector3d base = apex - length * d;
            const Vector3d u = d.unitOrthogonal();
            const Vector3d v = d.cross(u);

            size_t w = 0;
            const auto put = [&](const Vector3d& p, const Vector3d& n)
            {
                pos_stage_[w] = static_cast<float>(p.x()); normal_stage_[w] = static_cast<float>(n.x()); ++w;
                pos_stage_[w] = static_cast<float>(p.y()); normal_stage_[w] = static_cast<float>(n.y()); ++w;
                pos_stage_[w] = static_cast<float>(p.z()); normal_stage_[w] = static_cast<float>(n.z()); ++w;
            };
            const auto ring = [&](int k) { const double a = 2.0 * M_PI * k / segments_; return base + radius * (std::cos(a) * u + std::sin(a) * v); };

            for (int k = 0; k < segments_; ++k) // side, flat-shaded per facet
            {
                const Vector3d p0 = ring(k), p1 = ring((k + 1) % segments_);
                Vector3d n = (p0 - apex).cross(p1 - apex);
                const double n_norm = n.norm();
                n = (n_norm > 1e-12) ? (n / n_norm) : d;
                put(apex, n); put(p0, n); put(p1, n);
            }
            for (int k = 0; k < segments_; ++k) // base cap fan, facing -d
            {
                const Vector3d p0 = ring(k), p1 = ring((k + 1) % segments_);
                put(base, -d); put(p1, -d); put(p0, -d);
            }
        }

        glBindBuffer(GL_ARRAY_BUFFER, vbo_pos_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<long long>(pos_stage_.size() * sizeof(float)), pos_stage_.data());
        glBindBuffer(GL_ARRAY_BUFFER, vbo_normal_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<long long>(normal_stage_.size() * sizeof(float)), normal_stage_.data());
    }

    void ConeMesh::draw() const
    {
        if (vao_ == 0) return;
        glBindVertexArray(vao_);
        glDrawArrays(GL_TRIANGLES, 0, n_verts_);
    }

    void ConeMesh::release()
    {
        if (vbo_normal_) glDeleteBuffers(1, &vbo_normal_);
        if (vbo_pos_) glDeleteBuffers(1, &vbo_pos_);
        if (vao_) glDeleteVertexArrays(1, &vao_);
        vao_ = vbo_pos_ = vbo_normal_ = 0;
        n_verts_ = 0;
    }

    ConeMesh::~ConeMesh() { release(); }

    ConeMesh::ConeMesh(ConeMesh&& other) noexcept
        : vao_(other.vao_), vbo_pos_(other.vbo_pos_), vbo_normal_(other.vbo_normal_),
          segments_(other.segments_), n_verts_(other.n_verts_),
          pos_stage_(std::move(other.pos_stage_)), normal_stage_(std::move(other.normal_stage_))
    {
        other.vao_ = other.vbo_pos_ = other.vbo_normal_ = 0;
        other.segments_ = other.n_verts_ = 0;
    }

    ConeMesh& ConeMesh::operator=(ConeMesh&& other) noexcept
    {
        if (this != &other)
        {
            release();
            vao_ = other.vao_; vbo_pos_ = other.vbo_pos_; vbo_normal_ = other.vbo_normal_;
            segments_ = other.segments_; n_verts_ = other.n_verts_;
            pos_stage_ = std::move(other.pos_stage_);
            normal_stage_ = std::move(other.normal_stage_);
            other.vao_ = other.vbo_pos_ = other.vbo_normal_ = 0;
            other.segments_ = other.n_verts_ = 0;
        }
        return *this;
    }

    // ---------------------------------------------------------------- LineMesh

    void LineMesh::init(int n_points, LineMode mode)
    {
        if (n_points < 2)
            throw invalid_argument("LineMesh::init: n_points must be >= 2.");

        release();
        n_points_ = n_points;
        mode_ = mode;
        pos_stage_.assign(static_cast<size_t>(n_points_) * 3, 0.0f);

        glGenVertexArrays(1, &vao_);
        glBindVertexArray(vao_);

        glGenBuffers(1, &vbo_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<long long>(pos_stage_.size() * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

        glBindVertexArray(0);
    }

    void LineMesh::update(const vector<Vector3d>& points)
    {
        if (static_cast<int>(points.size()) != n_points_)
            throw invalid_argument("LineMesh::update: points.size() must equal n_points.");

        for (int i = 0; i < n_points_; ++i)
        {
            pos_stage_[static_cast<size_t>(i) * 3 + 0] = static_cast<float>(points[static_cast<size_t>(i)].x());
            pos_stage_[static_cast<size_t>(i) * 3 + 1] = static_cast<float>(points[static_cast<size_t>(i)].y());
            pos_stage_[static_cast<size_t>(i) * 3 + 2] = static_cast<float>(points[static_cast<size_t>(i)].z());
        }
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<long long>(pos_stage_.size() * sizeof(float)), pos_stage_.data());
    }

    void LineMesh::draw() const
    {
        if (vao_ == 0) return;
        glBindVertexArray(vao_);
        glDrawArrays(mode_ == LineMode::Strip ? GL_LINE_STRIP : GL_LINES, 0, n_points_);
    }

    void LineMesh::release()
    {
        if (vbo_) glDeleteBuffers(1, &vbo_);
        if (vao_) glDeleteVertexArrays(1, &vao_);
        vao_ = vbo_ = 0;
        n_points_ = 0;
    }

    LineMesh::~LineMesh() { release(); }

    LineMesh::LineMesh(LineMesh&& other) noexcept
        : vao_(other.vao_), vbo_(other.vbo_), n_points_(other.n_points_), mode_(other.mode_), pos_stage_(std::move(other.pos_stage_))
    {
        other.vao_ = other.vbo_ = 0;
        other.n_points_ = 0;
    }

    LineMesh& LineMesh::operator=(LineMesh&& other) noexcept
    {
        if (this != &other)
        {
            release();
            vao_ = other.vao_; vbo_ = other.vbo_; n_points_ = other.n_points_; mode_ = other.mode_;
            pos_stage_ = std::move(other.pos_stage_);
            other.vao_ = other.vbo_ = 0;
            other.n_points_ = 0;
        }
        return *this;
    }
}
