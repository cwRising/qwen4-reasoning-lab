CXX ?= g++
FLAGS = -std=c++17 -Wall -Wextra -pthread

test:        ## unit tests under AddressSanitizer + UndefinedBehaviorSanitizer
	$(CXX) $(FLAGS) -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all \
	    ngram_overlap.cpp test_ngram_overlap.cpp -o /tmp/test_ngram_overlap
	/tmp/test_ngram_overlap

lib:
	../scripts/build_native.sh
