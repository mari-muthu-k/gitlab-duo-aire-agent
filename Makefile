.PHONY: up down rebuild restart logs shell clean nuke

# Config
COMPOSE_FILE ?= docker-compose.yml
SERVICE      ?=   # target all services

# Default: force rebuild + run
up: rebuild

rebuild:
	docker compose -f $(COMPOSE_FILE) down --remove-orphans
	docker compose -f $(COMPOSE_FILE) build --no-cache $(SERVICE)
	docker compose -f $(COMPOSE_FILE) up -d $(SERVICE)

# Softer restart (no rebuild, just bounce containers)
restart:
	docker compose -f $(COMPOSE_FILE) down --remove-orphans
	docker compose -f $(COMPOSE_FILE) up -d $(SERVICE)

# Stop
down:
	docker compose -f $(COMPOSE_FILE) down --remove-orphans

# Logs
logs:
	docker compose -f $(COMPOSE_FILE) logs -f $(SERVICE)

# Shell into a running service
shell:
	docker compose -f $(COMPOSE_FILE) exec $(SERVICE) /bin/sh

# Remove stopped containers + dangling images 
clean:
	docker compose -f $(COMPOSE_FILE) down --remove-orphans
	docker image prune -f

# Nuclear option: wipe images, volumes, networks created by this compose nuke:
	docker compose -f $(COMPOSE_FILE) down --rmi all --volumes --remove-orphans
	docker image prune -f