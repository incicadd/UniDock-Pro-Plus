#include "ligand_archive.h"
#include <archive.h>
#include <archive_entry.h>

static bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static std::string error_string(struct archive* a) {
    const char* s = archive_error_string(a);
    return s ? s : "unknown error";
}

LigandArchiveReader::LigandArchiveReader(const std::string& path)
    : m_archive(archive_read_new()), m_path(path) {
    archive_read_support_filter_all(m_archive);
    archive_read_support_format_all(m_archive);
    const size_t block_size = 1 << 20;
    // A NULL filename makes libarchive read stdin
    int r = archive_read_open_filename(m_archive, path == "-" ? NULL : path.c_str(), block_size);
    if (r != ARCHIVE_OK) {
        std::string message = "cannot open archive " + path + ": " + error_string(m_archive);
        archive_read_free(m_archive);
        m_archive = NULL;
        throw archive_error(message);
    }
}

LigandArchiveReader::~LigandArchiveReader() {
    if (m_archive) archive_read_free(m_archive);
}

bool LigandArchiveReader::next_header(std::string& member_name) {
    struct archive_entry* entry;
    while (true) {
        int r = archive_read_next_header(m_archive, &entry);
        if (r == ARCHIVE_EOF) return false;
        if (r < ARCHIVE_WARN)
            throw archive_error("cannot read archive " + m_path + ": "
                                + error_string(m_archive));

        const char* name = archive_entry_pathname(entry);
        if (!name || archive_entry_filetype(entry) != AE_IFREG) continue;
        member_name = name;
        std::string base = member_name.substr(member_name.rfind('/') + 1);  // npos + 1 == 0
        if (!ends_with(member_name, ".pdbqt") || base.compare(0, 2, "._") == 0) continue;
        m_entry_size = archive_entry_size_is_set(entry) ? archive_entry_size(entry) : -1;
        return true;
    }
}

bool LigandArchiveReader::next(std::string& member_name, std::string& content) {
    if (!next_header(member_name)) return false;
    content.clear();
    if (m_entry_size >= 0) content.reserve(m_entry_size);
    char buf[65536];
    la_ssize_t n;
    while ((n = archive_read_data(m_archive, buf, sizeof(buf))) > 0) content.append(buf, n);
    if (n < 0)
        throw archive_error("cannot read " + member_name + " from archive " + m_path + ": "
                            + error_string(m_archive));
    return true;
}

size_t LigandArchiveReader::skip(size_t n) {
    std::string member_name;
    size_t skipped = 0;
    // libarchive skips the unread data of a member when the next header is read
    while (skipped < n && next_header(member_name)) ++skipped;
    return skipped;
}

std::string flatten_member_name(const std::string& member_name) {
    std::string s = member_name;
    while (s.compare(0, 2, "./") == 0) s.erase(0, 2);
    while (!s.empty() && s[0] == '/') s.erase(0, 1);
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        if (ch == '/')
            out += "__";
        else if (ch == ' ')
            out += '_';
        else
            out += ch;
    }
    return out;
}
