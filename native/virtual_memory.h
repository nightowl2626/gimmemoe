#pragma once

#include <cstddef>

size_t pageSize();
void * reserveAddressSpace(size_t bytes);
bool commitPages(void * addr, size_t bytes);
bool releasePages(void * addr, size_t bytes);
void releaseAddressSpace(void * addr, size_t bytes);
