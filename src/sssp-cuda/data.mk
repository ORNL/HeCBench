SSSP_DATA_DIR := ../sssp-cuda
SSSP_ARCHIVE := $(SSSP_DATA_DIR)/data.tar.gz
SSSP_INPUT := $(SSSP_DATA_DIR)/input/NYR_input.dat
SSSP_REFERENCE := $(SSSP_DATA_DIR)/output/NYR_bfs.out

.PHONY: sssp-data
sssp-data:
	@if [ ! -s "$(SSSP_INPUT)" ] || [ ! -s "$(SSSP_REFERENCE)" ] || \
	    [ "$(SSSP_ARCHIVE)" -nt "$(SSSP_INPUT)" ] || \
	    [ "$(SSSP_ARCHIVE)" -nt "$(SSSP_REFERENCE)" ]; then \
		test -f "$(SSSP_ARCHIVE)" || { \
			echo "Missing $(SSSP_ARCHIVE); run 'dvc pull' from the repository root." >&2; \
			exit 1; \
		}; \
		tar --no-same-owner -xzmf "$(SSSP_ARCHIVE)" -C "$(SSSP_DATA_DIR)"; \
	fi
