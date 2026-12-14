LAUNCHER ?=

.PHONY: all clean run

# The Makefile in src builds the program. A copy is staged at the benchmark root.
all:
	$(MAKE) -C src
	cp -f src/main main

clean:
	$(MAKE) -C src clean
	rm -f main

../data/mf-sgd/ratings.bin:
	sh ../data/mf-sgd/fetch.sh

# The Netflix Prize data is not available (see ../data/mf-sgd/DATA-NOTICE), so
# the run uses a synthetic rating matrix of the same shape. The options are
# those of the Netflix run script of cuMF_SGD.
run: all ../data/mf-sgd/ratings.bin
	$(LAUNCHER) ./main -g 1 -l 0.05 -a 0.08 -b 0.3 -u 1 -v 1 -x 1 -y 1 -s 750 -k 128 -t 20 \
	  ../data/mf-sgd/ratings.bin ../data/mf-sgd/model.bin
