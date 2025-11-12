.PHONY: down up status restart permission local image clean

down:
	docker rm -f airflow-docker-mlflow_serving-1
	docker compose down --remove-orphans
	docker container prune -f

up:
	docker compose up --build -d

status:
	docker logs -f airflow-docker-airflow-webserver-1

restart:
	docker compose restart

permission:
	sudo chown -R 50000:50000 ./logs
	sudo chown -R 50000:50000 ./mlruns
	sudo chown -R 50000:50000 ../airflow-data
	sudo chown -R 50000:50000 ./prisma/node_modules
	sudo chown -R 50000:50000 ../scripts
	sudo chown -R 50000:50000 ./dags


local:
	sudo chown -R 1000:1000 ./logs
	sudo chown -R 1000:1000 ./mlruns
	sudo chown -R 1000:1000 ../airflow-data
	sudo chown -R 1000:1000 ../scripts
	sudo chown -R 1000:1000 ./dags

image:
	@echo "Building all Docker images"
	# Build Airflow first (base dependency)
	docker build -t custom-airflow:2.8.1 .
	# Then build independent images in parallel
	@{ \
	  docker build -f Dockerfile.mlflow -t custom-mlflow:2.17.0 . & \
	  docker build -f prisma/Dockerfile -t prisma-api . & \
	  docker build -f prisma/Dockerfile.studio -t prisma-studio . & \
	  wait; \
	}
	@echo "All images built successfully."

clean:
	docker image prune -f
	docker builder prune -f

nuke:
	# Kill typical hard-coded names (if your compose uses container_name)
	- docker rm -f ci_mlflow ci_postgres ci_prisma_postgres ci_prisma_api ci_prisma_studio ci_airflow_webserver ci_airflow_scheduler 2>/dev/null || true
	# Kill anything from old runs matching common prefixes
	- docker rm -f $$(docker ps -aq --filter "name=^ci_airflow_" --filter "name=airflow-docker" --filter "name=^prisma") 2>/dev/null || true
	# Down the current workspace app completely
	- docker-compose down -v --remove-orphans || true
	# Prune dead volumes and orphan networks (safe)
	- docker volume prune -f || true
	- docker network prune -f || true

bruteforce_permsissions:
	@DIRS="./logs ./mlruns ../airflow-data ./prisma ./prisma/node_modules ../scripts ./dags"; \
	for d in $$DIRS; do \
	  if [ -e "$$d" ]; then \
	    sudo chmod -R a+rwX "$$d" || true; \
	    sudo find "$$d" -type d -exec chmod a+rwx {} + || true; \
	  fi; \
	done; \

ci_permissions:
	@echo "Setting up directory permissions for CI..."
	@DIRS="./logs ./mlruns ../airflow-data ./prisma ./prisma/node_modules ../scripts ./dags"; \
	for d in $$DIRS; do \
	  if [ -e "$$d" ]; then \
	    echo "Fixing permissions for $$d"; \
	    mkdir -p $$d; \
		chmod -R a+rwX "$$d" || true; \
	    find "$$d" -type d -exec chmod a+rwx {} + || true; \
	  else \
	    echo "Creating directory $$d"; \
	    mkdir -p $$d; \
	    chmod -R a+rwX "$$d" || true; \
	    find "$$d" -type d -exec chmod a+rwx {} + || true; \
	  fi; \
	done;
	@echo "Directory permissions set for CI environment"

ci_setup: ci_permissions bruteforce_permsissions image nuke clean down