IMAGE ?= yubi-bond-engine

.PHONY: run
run:
	docker build -t $(IMAGE) .
	docker run --rm -v "$(CURDIR)/output:/app/output" $(IMAGE)
