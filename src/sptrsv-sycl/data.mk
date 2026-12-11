SPTRSV_INPUT := ../sptrsv-sycl/lp1.mtx

$(SPTRSV_INPUT): $(SPTRSV_INPUT).tgz
	@tmp=$$(mktemp "$@.XXXXXX") || exit 1; \
	trap 'rm -f "$$tmp"' 0; \
	tar -xOzf "$<" lp1.mtx > "$$tmp" && mv -f "$$tmp" "$@"
