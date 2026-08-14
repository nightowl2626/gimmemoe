#include "expert_file_reader.h"

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

void require(bool condition) {
    if (!condition) {
        std::abort();
    }
}

int main() {
    const std::string path = (std::filesystem::temp_directory_path() / "expert_reader_fixture.bin").string();
    {
        std::ofstream out(path, std::ios::binary);
        for (int i = 0; i < 16384; ++i) {
            const char c = static_cast<char>(i % 251);
            out.write(&c, 1);
        }
    }

    ExpertFileReader reader;
    require(reader.open(path));

    char buffer[17] = {};
    require(reader.readExact(13, sizeof(buffer), buffer));
    for (size_t i = 0; i < sizeof(buffer); ++i) {
        require(static_cast<unsigned char>(buffer[i]) == static_cast<unsigned char>((13 + i) % 251));
    }
    require(reader.stats().requested_expert_bytes == sizeof(buffer));
    require(reader.stats().actual_file_bytes_read >= sizeof(buffer));
    require(reader.stats().expert_reads == 1);

    char second[17] = {};
    require(reader.readExact(13, sizeof(second), second));
    require(std::memcmp(buffer, second, sizeof(buffer)) == 0);
    const uint64_t allocations_after_reuse = reader.stats().direct_buffer_allocations;
    require(allocations_after_reuse <= 1);

    char larger[5000] = {};
    require(reader.readExact(4097, sizeof(larger), larger));
    for (size_t i = 0; i < sizeof(larger); ++i) {
        require(static_cast<unsigned char>(larger[i]) == static_cast<unsigned char>((4097 + i) % 251));
    }
    require(reader.stats().expert_reads == 3);
    require(reader.stats().direct_buffer_allocations <= allocations_after_reuse + 1);

    reader.close();
    std::remove(path.c_str());
    return 0;
}
