#include <assert.h>

#include "handle_table.h"

enum { entry_count = 4096 };
static struct handle_entry entries[entry_count];
static size_t released;

static void release(struct handle_entry *entry) {
    assert(entry->id % 2 == 0);
    ++released;
}

int main(void) {
    struct handle_table table = {0};
    assert(handle_table_get(&table, 1) == NULL);
    assert(handle_table_remove(&table, 1) == NULL);
    assert(!handle_table_insert(&table, 0, entries));
    for (uint64_t id = 1; id <= entry_count; ++id) {
        assert(handle_table_insert(&table, id, &entries[id - 1]));
    }
    assert(!handle_table_insert(&table, entry_count, entries));
    for (uint64_t id = 1; id <= entry_count; ++id) {
        assert(handle_table_get(&table, id) == &entries[id - 1]);
        if (id % 2 != 0) {
            assert(handle_table_remove(&table, id) == &entries[id - 1]);
            assert(handle_table_get(&table, id) == NULL);
        }
    }
    assert(table.count == entry_count / 2);
    handle_table_destroy(&table, release);
    assert(released == entry_count / 2 && table.buckets == NULL && table.count == 0);
    assert(handle_table_insert(&table, UINT64_MAX, entries));
    assert(handle_table_remove(&table, UINT64_MAX) == entries);
    handle_table_destroy(&table, release);
    return 0;
}
