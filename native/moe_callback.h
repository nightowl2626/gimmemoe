#pragma once

#include "expert_cache.h"
#include "moe_pager.h"

class MoeRoutingCallback {
public:
    MoeRoutingCallback(ExpertCache & cache, MoePager & pager);
    void onExpertSelected(const ExpertBundle & expert);

private:
    ExpertCache & cache_;
    MoePager & pager_;
};
