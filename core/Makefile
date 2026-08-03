# mznn core — build the single-engine shared library.
#   make            -> build/libmznn.so
#   make clean      -> remove build artifacts
#   make test       -> build & run the C++ self-test

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -fPIC
INCLUDES := -Iinclude
SRCDIR   := src
BUILDDIR := build

LIB_SRC := $(SRCDIR)/c_api.cpp

.PHONY: all clean test

all: $(BUILDDIR)/libmznn.so $(BUILDDIR)/mznn

$(BUILDDIR)/mznn: tools/mznn_cli.cpp $(wildcard include/mznn/*.hpp) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -o $@ tools/mznn_cli.cpp

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

$(BUILDDIR)/libmznn.so: $(LIB_SRC) $(wildcard include/mznn/*.hpp) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -shared -o $@ $<

test: all $(BUILDDIR)/test_core
	$(BUILDDIR)/test_core

$(BUILDDIR)/test_core: tests/test_core.cpp $(LIB_SRC) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -o $@ tests/test_core.cpp

clean:
	rm -rf $(BUILDDIR)
