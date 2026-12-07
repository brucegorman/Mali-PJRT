#ifndef MALI_HANDLE_TABLE_H_
#define MALI_HANDLE_TABLE_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct handle_entry {
    struct handle_entry *next;
    uint64_t id;
};

struct handle_table {
    struct handle_entry **buckets;
    size_t capacity;
    size_t count;
};

bool handle_table_insert(struct handle_table *table, uint64_t id, struct handle_entry *entry);
struct handle_entry *handle_table_get(const struct handle_table *table, uint64_t id);
struct handle_entry *handle_table_remove(struct handle_table *table, uint64_t id);
void handle_table_destroy(struct handle_table *table, void (*release)(struct handle_entry *));

#endif
