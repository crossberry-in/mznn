# mznn Java binding build/run
#   make run      -> compile and run the XOR example (requires core/build/mznn)
#   make clean

JC     := javac
JFLAGS := -encoding UTF-8 -d build
SRC    := src/mznn/*.java
EXAMPLES := examples/*.java

.PHONY: all run clean

all: classes

classes: $(SRC)
	$(JC) $(JFLAGS) $(SRC)

run: classes $(EXAMPLES)
	$(JC) -cp build $(JFLAGS) $(EXAMPLES)
	java -cp build:examples Xor

clean:
	rm -rf build
