MCPR_INPUT := ../mcpr-cuda/alphas.csv

$(MCPR_INPUT): $(MCPR_INPUT).bz2
	@tmp=$$(mktemp "$@.XXXXXX") || exit 1; \
	trap 'rm -f "$$tmp"' 0; \
	bzip2 -dc "$<" > "$$tmp" && mv -f "$$tmp" "$@"
