.PHONY: install train test start verify docker

install:
	npm install

train:
	npm run train

test:
	npm test

start:
	npm start

verify:
	npm run verify

docker:
	docker compose up --build
