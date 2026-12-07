// A small PNG encoder: rows filtered by their left neighbour, compressed with deflate's fixed
// Huffman codes and a greedy match search.

#include "sorosimpp/viz/PngWriter.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>

namespace sorosimpp
{
    namespace
    {
        using Bytes = std::vector<unsigned char>;

        // Bits packed least significant first (deflate order).
        struct BitWriter
        {
            Bytes& out;
            std::uint32_t acc = 0;
            int count = 0;
            void put(std::uint32_t value, int bits)
            {
                acc |= value << count;
                for (count += bits; count >= 8; count -= 8, acc >>= 8) out.push_back(static_cast<unsigned char>(acc));
            }
            void put_code(std::uint32_t code, int bits) // Huffman codes: most significant bit first
            {
                std::uint32_t reversed = 0;
                for (int i = 0; i < bits; ++i) reversed |= ((code >> i) & 1u) << (bits - 1 - i);
                put(reversed, bits);
            }
            void finish() { if (count > 0) put(0, 8 - count); }
        };

        // Fixed literal/length codes (RFC 1951, 3.2.6).
        void put_symbol(BitWriter& w, int s)
        {
            if (s < 144) w.put_code(0x30u + s, 8);
            else if (s < 256) w.put_code(0x190u + (s - 144), 9);
            else if (s < 280) w.put_code(static_cast<std::uint32_t>(s - 256), 7);
            else w.put_code(0xC0u + (s - 280), 8);
        }

        constexpr std::array<int, 29> LENGTH_BASE = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43,
                                                     51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
        constexpr std::array<int, 29> LENGTH_BITS = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3,
                                                     3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
        constexpr std::array<int, 30> DIST_BASE = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
                                                   1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
        constexpr std::array<int, 30> DIST_BITS = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
                                                   9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

        template <std::size_t N>
        int bucket(const std::array<int, N>& base, int value)
        {
            return static_cast<int>(std::upper_bound(base.begin(), base.end(), value) - base.begin()) - 1;
        }

        // One deflate block with fixed codes.
        void deflate(const Bytes& in, Bytes& out)
        {
            BitWriter w{out};
            w.put(1, 1); // last block
            w.put(1, 2); // fixed codes
            const int n = static_cast<int>(in.size());
            std::vector<int> head(1 << 15, -1); // last position of each 3-byte hash
            const auto hash = [&](int i) { return ((in[i] << 10) ^ (in[i + 1] << 5) ^ in[i + 2]) & 0x7fff; };
            for (int i = 0; i < n;)
            {
                int length = 0, distance = 0;
                if (i + 3 <= n)
                {
                    int& last = head[hash(i)];
                    if (last >= 0 && i - last <= 32768)
                    {
                        const int limit = std::min(258, n - i);
                        while (length < limit && in[last + length] == in[i + length]) ++length;
                        distance = i - last;
                    }
                    last = i;
                }
                if (length < 3)
                {
                    put_symbol(w, in[i++]);
                    continue;
                }
                const int l = bucket(LENGTH_BASE, length), d = bucket(DIST_BASE, distance);
                put_symbol(w, 257 + l);
                w.put(static_cast<std::uint32_t>(length - LENGTH_BASE[l]), LENGTH_BITS[l]);
                w.put_code(static_cast<std::uint32_t>(d), 5);
                w.put(static_cast<std::uint32_t>(distance - DIST_BASE[d]), DIST_BITS[d]);
                for (int k = 1; k < length && i + k + 3 <= n; ++k) head[hash(i + k)] = i + k;
                i += length;
            }
            put_symbol(w, 256); // end of block
            w.finish();
        }

        void put_big_endian(Bytes& out, std::uint32_t v)
        {
            for (int shift = 24; shift >= 0; shift -= 8) out.push_back(static_cast<unsigned char>(v >> shift));
        }

        std::uint32_t crc32(const unsigned char* p, std::size_t n)
        {
            static const std::array<std::uint32_t, 256> table = []
            {
                std::array<std::uint32_t, 256> t{};
                for (std::uint32_t i = 0; i < 256; ++i)
                {
                    std::uint32_t c = i;
                    for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                    t[i] = c;
                }
                return t;
            }();
            std::uint32_t c = 0xFFFFFFFFu;
            for (std::size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
            return c ^ 0xFFFFFFFFu;
        }

        std::uint32_t adler32(const Bytes& data)
        {
            std::uint32_t a = 1, b = 0;
            for (unsigned char v : data)
            {
                a = (a + v) % 65521u;
                b = (b + a) % 65521u;
            }
            return (b << 16) | a;
        }

        void put_chunk(Bytes& file, const char* type, const Bytes& data)
        {
            put_big_endian(file, static_cast<std::uint32_t>(data.size()));
            const std::size_t start = file.size();
            file.insert(file.end(), type, type + 4);
            file.insert(file.end(), data.begin(), data.end());
            put_big_endian(file, crc32(file.data() + start, file.size() - start));
        }
    } // namespace

    bool write_png(const std::string& path, int width, int height, const std::vector<unsigned char>& rgb)
    {
        const std::size_t row = static_cast<std::size_t>(width) * 3;
        if (width <= 0 || height <= 0 || rgb.size() != row * height) return false;

        Bytes filtered; // per row: filter type 1 (difference to the left pixel), then the bytes
        filtered.reserve((row + 1) * height);
        for (int y = 0; y < height; ++y)
        {
            const unsigned char* p = rgb.data() + row * y;
            filtered.push_back(1);
            for (std::size_t x = 0; x < row; ++x)
                filtered.push_back(static_cast<unsigned char>(p[x] - (x >= 3 ? p[x - 3] : 0)));
        }

        Bytes header, data = {0x78, 0x01}; // zlib header
        put_big_endian(header, static_cast<std::uint32_t>(width));
        put_big_endian(header, static_cast<std::uint32_t>(height));
        header.insert(header.end(), {8, 2, 0, 0, 0}); // 8 bits, RGB
        deflate(filtered, data);
        put_big_endian(data, adler32(filtered));

        Bytes file = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
        put_chunk(file, "IHDR", header);
        put_chunk(file, "IDAT", data);
        put_chunk(file, "IEND", {});

        std::error_code ec;
        const std::filesystem::path dir = std::filesystem::path(path).parent_path();
        if (!dir.empty()) std::filesystem::create_directories(dir, ec);
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
        return static_cast<bool>(out);
    }
}
