#pragma once

namespace benzene::host {

struct Option {
    const char * name;
    const char ** value;
    bool * present = nullptr;
};

bool parse_command_line(int argc, char ** argv, int positional, const Option * options, int option_count,
                        const char * usage);

bool parse_integer(const char * text, const char * what, int minimum, int maximum, int * value);

bool parse_float(const char * text, const char * what, float minimum, float maximum, float * value);

}
