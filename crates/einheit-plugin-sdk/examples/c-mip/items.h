/* The items of the c-mip plugin, one per source file, and what they share. */
#ifndef C_MIP_ITEMS_H
#define C_MIP_ITEMS_H

#include <einheit_mip_plugin.h>

#include <stdint.h>
#include <string.h>

/* A string literal as an EhStr. */
#define EH_LITERAL(s) {(const uint8_t *)(s), sizeof(s) - 1}

/* Report `message` through `error`, if the caller gave one. */
static inline void fail(EhError *error, const char *message) {
    if (error != NULL && error->set != NULL) {
        EhStr m = {(const uint8_t *)message, strlen(message)};
        error->set(error->host, m);
    }
}

/* brancher.c */
extern const EhMipBrancherTable max_cost_table;
extern const EhSettingSpec max_cost_settings[1];
/* heuristic.c */
extern const EhMipHeuristicTable round_down_table;
/* separator.c */
extern const EhMipSeparatorTable cover_table;
/* subtours.c */
extern const EhMipLazyTable subtours_table;

#endif
