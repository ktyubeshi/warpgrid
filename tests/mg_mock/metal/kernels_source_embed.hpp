#pragma once
#ifndef WARPGRID_MG_FAKE_COMMANDS
#error "This stand-in for the generated shader source is for test_mg_metal_commands.mm only"
#endif

// model.mm defines load() in the same translation unit. The mock never calls it.
static constexpr char kMetalSourceBytes[] = "";
static constexpr unsigned int kMetalSourceLen = 0;
#define WARPGRID_MG_MOCK_SOURCE_INCLUDED 1
