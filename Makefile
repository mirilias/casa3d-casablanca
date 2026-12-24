ZONE ?= twin_center_massira
GPU ?= gcp_g4
QUALITY ?=
TRAINER ?=
COOKIES ?=
PORT ?= 8080

QUALITY_FLAG := $(if $(QUALITY),--quality $(QUALITY),)
TRAINER_FLAG := $(if $(TRAINER),--trainer $(TRAINER),)
COOKIES_FLAG := $(if $(COOKIES),--cookies $(COOKIES),)

.PHONY: help zones estimate plan plan-offline live restore train osm viewer test clean

help:
	@echo "Casa3D v1.1.0 ONLINE-MAX — Commandes principales:"
	@echo "  make zones                                                 Lister les boulevards pre-configures (Maarif / CFC)"
	@echo "  make estimate ZONE=... GPU=gcp_g4 [QUALITY=max|ultra]      Estimer VRAM, RAM, disque, SPZ et cout GPU Cloud"
	@echo "                                                             GPUs: gcp_g4 (96GB+RT), l40s (48GB+RT), h100, a100, gcp_a100_80, rtx4090, gcp_l4"
	@echo "  make plan ZONE=... [QUALITY=max] [TRAINER=...]             Generer OSM 3D + scripts GPU + manifests Spark 2.4 (CPU/dry-run)"
	@echo "  make plan-offline ZONE=... [QUALITY=max]                   Idem en mode hors-ligne (reperes Casablanca integres)"
	@echo "  make live ZONE=... [QUALITY=max] [TRAINER=3dgrut] [COOKIES=cookies.txt]"
	@echo "                                                             Executer tout le pipeline GPU en mode LIVE (Etapes 0 -> 3.5 SeedVR2 -> 6)"
	@echo "  make restore ZONE=... [QUALITY=max]                        Generer le plan SeedVR2 post-SfM (Etape 3.5)"
	@echo "  make train ZONE=... TRAINER=3dgrut                         Generer le plan d'entrainement (gsplat | 3dgrut | 3dgrt)"
	@echo "  make viewer PORT=8080                                      Servir le visualiseur Web 3D 360° Cinema (Spark 2.4 + Three.js r180)"
	@echo "  make test                                                  Lancer la suite de tests unitaires"

zones:
	PYTHONPATH=. python3 -m casa3d.cli zones

estimate:
	PYTHONPATH=. python3 -m casa3d.cli estimate --zone $(ZONE) --gpu $(GPU) $(QUALITY_FLAG)

plan:
	PYTHONPATH=. python3 -m casa3d.cli run --zone $(ZONE) $(QUALITY_FLAG) $(TRAINER_FLAG) $(COOKIES_FLAG)

plan-offline:
	PYTHONPATH=. python3 -m casa3d.cli run --zone $(ZONE) --offline $(QUALITY_FLAG) $(TRAINER_FLAG) $(COOKIES_FLAG)

live:
	PYTHONPATH=. python3 -m casa3d.cli run --zone $(ZONE) --live $(QUALITY_FLAG) $(TRAINER_FLAG) $(COOKIES_FLAG)

restore:
	PYTHONPATH=. python3 -m casa3d.cli restore --zone $(ZONE) $(QUALITY_FLAG)

train:
	PYTHONPATH=. python3 -m casa3d.cli train --zone $(ZONE) $(QUALITY_FLAG) $(TRAINER_FLAG)

osm:
	PYTHONPATH=. python3 -m casa3d.cli osm --zone $(ZONE)

viewer:
	python3 -m http.server $(PORT) --directory viewer

test:
	PYTHONPATH=. python3 -m unittest discover -s tests -v

clean:
	rm -rf runs/
