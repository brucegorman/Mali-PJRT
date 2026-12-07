#include <stdlib.h>

#include "handle_table.h"

static size_t bucket_index(uint64_t id, size_t capacity) {
    // Mix both halves before masking. Buffer and executable IDs share a sequence.
    id ^= id >> 33;
    id *= UINT64_C(0xff51afd7ed558ccd);
    id ^= id >> 33;
    return (size_t)id & (capacity - 1);
}

static struct handle_entry **find_entry(const struct handle_table *table, uint64_t id) {
    struct handle_entry **link = &table->buckets[bucket_index(id, table->capacity)];
    while (*link != NULL && (*link)->id != id) link = &(*link)->next;
    return link;
}

static bool grow(struct handle_table *table) {
    if (table->capacity > SIZE_MAX / 2 / sizeof(*table->buckets)) return false;
    const size_t capacity = table->capacity ? table->capacity * 2 : 16;
    struct handle_entry **buckets = calloc(capacity, sizeof(*buckets));
    if (buckets == NULL) return false;
    for (size_t i = 0; i < table->capacity; ++i) {
        struct handle_entry *entry = table->buckets[i];
        while (entry != NULL) {
            struct handle_entry *next = entry->next;
            size_t index = bucket_index(entry->id, capacity);
            entry->next = buckets[index];
            buckets[index] = entry;
            entry = next;
        }
    }
    free(table->buckets);
    table->buckets = buckets;
    table->capacity = capacity;
    return true;
}

bool handle_table_insert(struct handle_table *table, uint64_t id, struct handle_entry *entry) {
    if (!id || handle_table_get(table, id) != NULL) return false;
    if (table->count == table->capacity && !grow(table)) return false;
    size_t index = bucket_index(id, table->capacity);
    *entry = (struct handle_entry){.id = id, .next = table->buckets[index]};
    table->buckets[index] = entry;
    ++table->count;
    return true;
}

struct handle_entry *handle_table_get(const struct handle_table *table, uint64_t id) {
    return table->capacity ? *find_entry(table, id) : NULL;
}

struct handle_entry *handle_table_remove(struct handle_table *table, uint64_t id) {
    if (!table->capacity) return NULL;
    struct handle_entry **link = find_entry(table, id);
    struct handle_entry *entry = *link;
    if (entry != NULL) {
        *link = entry->next;
        entry->next = NULL;
        --table->count;
    }
    return entry;
}

void handle_table_destroy(struct handle_table *table, void (*release)(struct handle_entry *)) {
    for (size_t i = 0; i < table->capacity; ++i) {
        struct handle_entry *entry = table->buckets[i];
        while (entry != NULL) {
            struct handle_entry *next = entry->next;
            release(entry);
            entry = next;
        }
    }
    free(table->buckets);
    *table = (struct handle_table){0};
}
