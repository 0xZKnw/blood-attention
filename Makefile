BLOOD ?= $(HOME)/.blood/bin/blood

.PHONY: deps check test clean

deps:
	$(BLOOD) pkg fetch

check: deps
	$(BLOOD) check
	$(BLOOD) lint

test: deps
	$(BLOOD) test attention --release

clean:
	rm -rf .blood
