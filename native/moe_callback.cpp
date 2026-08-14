#include "moe_callback.h"

MoeRoutingCallback::MoeRoutingCallback(ExpertCache & cache, MoePager & pager)
    : cache_(cache), pager_(pager) {}

void MoeRoutingCallback::onExpertSelected(const ExpertBundle & expert) {
    CacheAccess access = cache_.touch(expert);
    for (const auto & admitted : access.admitted) {
        pager_.prefetch(admitted);
    }
    for (const auto & evicted : access.evicted) {
        pager_.evict(evicted);
    }
}
