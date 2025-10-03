terraform {
  required_providers {
    docker = {
      source  = "kreuzwerker/docker"
      version = "~> 3.0"
    }
  }
  required_version = ">= 1.5.0"
}

provider "docker" {}

# Red para que los contenedores se vean entre sí
resource "docker_network" "ml_net" {
  name = "ml_net"
}

# Volumen compartido para pasar datos/artefactos entre contenedores
resource "docker_volume" "artifacts" {
  name = "ml-artifacts"
}

# ---------------------------
# IMAGEN: extractor
# ---------------------------
resource "docker_image" "extractor_img" {
  name = "ml-extractor:local"
  build {
    context    = "${path.module}/extractor"
    dockerfile = "Dockerfile"
  }
}

resource "docker_container" "extractor" {
  name         = "ml-extractor"
  image        = docker_image.extractor_img.image_id
  restart      = "no"
  must_run     = false
  networks_advanced { name = docker_network.ml_net.name }

  volumes {
    volume_name   = docker_volume.artifacts.name
    container_path = "/data"
    read_only     = false
  }

  command = ["python", "/app/extract.py", "--out", "/data/titanic.csv"]
}

# ---------------------------
# IMAGEN: trainer
# ---------------------------
resource "docker_image" "trainer_img" {
  name = "ml-trainer:local"
  build {
    context    = "${path.module}/trainer"
    dockerfile = "Dockerfile"
    build_args  = { CACHE_BUST = timestamp() }
  }
}


resource "docker_container" "trainer" {
  name     = "ml-trainer"
  image    = docker_image.trainer_img.image_id
  restart  = "no"
  must_run = false
  networks_advanced { name = docker_network.ml_net.name }

  # Comparte el mismo volumen
  volumes {
    volume_name    = docker_volume.artifacts.name
    container_path = "/data"
    read_only      = false
  }

  # Lee CSV, guarda resultados y modelo en /data
  command = [
    "python", "/app/train.py",
    "--csv", "/data/titanic.csv",
    "--model", "/data/titanic_pipeline.joblib",
    "--results", "/data/grid_results.csv"
  ]

  depends_on = [docker_container.extractor]
}

# ---------------------------
# IMAGEN: viewer (HTTP estático de /data)
# ---------------------------
resource "docker_image" "viewer_img" {
  name = "ml-viewer:local"
  build {
    context    = "${path.module}/viewer"
    dockerfile = "Dockerfile"
  }
}

resource "docker_container" "viewer" {
  name  = "ml-viewer"
  image = docker_image.viewer_img.image_id

  networks_advanced { name = docker_network.ml_net.name }

  volumes {
    volume_name    = docker_volume.artifacts.name
    container_path = "/data"
    read_only      = true
  }

  # Expone HTTP simple con listado de directorios
  ports {
    internal = 8000
    external = 8080
  }

  depends_on = [docker_container.trainer]
}
