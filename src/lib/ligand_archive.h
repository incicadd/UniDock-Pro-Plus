#ifndef VINA_LIGAND_ARCHIVE_H
#define VINA_LIGAND_ARCHIVE_H

#include <cstddef>
#include <stdexcept>
#include <string>

struct archive;  // libarchive handle, kept out of this header

// Unreadable, corrupt or truncated archive; the message comes from libarchive
struct archive_error : public std::runtime_error {
    archive_error(const std::string& message) : std::runtime_error(message) {}
};

// Streams .pdbqt members out of an archive (.tar, .tar.gz, .tgz, .tar.xz, .tar.zst, .zip, ...)
// without extracting to disk. Pass "-" to read from stdin.
class LigandArchiveReader {
public:
    explicit LigandArchiveReader(const std::string& path);  // can throw archive_error
    ~LigandArchiveReader();
    LigandArchiveReader(const LigandArchiveReader&) = delete;
    LigandArchiveReader& operator=(const LigandArchiveReader&) = delete;

    // Reads the next regular .pdbqt member. Returns false at end of archive.
    // Directories, other file types and macOS "._*" resource forks are skipped.
    // Throws archive_error on a corrupt or truncated archive.
    bool next(std::string& member_name, std::string& content);

    // Skips up to n .pdbqt members (same selection as next()) without copying their content.
    // Returns the number skipped, less than n only at end of archive.
    size_t skip(size_t n);

private:
    bool next_header(std::string& member_name);

    struct archive* m_archive;
    std::string m_path;
    long long m_entry_size = -1;  // size of the current member, -1 if unknown
};

// "sub/dir/x.pdbqt" -> "sub__dir__x.pdbqt", so outputs (named by basename) do not collide.
std::string flatten_member_name(const std::string& member_name);

#endif
