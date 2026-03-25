PYTHON ?= python
RSCRIPT ?= Rscript
MIDFOLDER ?= data/csv_data
RES ?= 64
EPOCHS ?= 50

.PHONY: help install cgr-all patches-all prep train-lnc train-mi train-circ train-all all clean-generated clean-models clean

help:
	@echo "SwinTransRNA Core Pipeline"
	@echo ""
	@echo "Available targets:"
	@echo "  install         Install Python dependencies from requirements.txt"
	@echo "  cgr-all         Generate CGR text files for all datasets"
	@echo "  patches-all     Split all CGR files into patch tensors"
	@echo "  prep            Run cgr-all and patches-all"
	@echo "  train-lnc       Train the lncRNA classifier"
	@echo "  train-mi        Train the miRNA classifier"
	@echo "  train-circ      Train the circRNA classifier"
	@echo "  train-all       Train all three classifiers"
	@echo "  all             Run prep and train-all"
	@echo "  clean-generated Remove generated CGR and patch intermediate files"
	@echo "  clean-models    Remove model outputs under results/models/model"
	@echo "  clean           Run clean-generated and clean-models"
	@echo ""
	@echo "Configurable variables:"
	@echo "  PYTHON=$(PYTHON)"
	@echo "  RSCRIPT=$(RSCRIPT)"
	@echo "  MIDFOLDER=$(MIDFOLDER)"
	@echo "  RES=$(RES)"
	@echo "  EPOCHS=$(EPOCHS)"

install:
	$(PYTHON) -m pip install -r requirements.txt

cgr-all:
	$(RSCRIPT) scripts/generate_cgr.R $(MIDFOLDER)/lncTrain DNA $(RES)
	$(RSCRIPT) scripts/generate_cgr.R $(MIDFOLDER)/lncTest DNA $(RES)
	$(RSCRIPT) scripts/generate_cgr.R $(MIDFOLDER)/miTrain DNA $(RES)
	$(RSCRIPT) scripts/generate_cgr.R $(MIDFOLDER)/miTest DNA $(RES)
	$(RSCRIPT) scripts/generate_cgr.R $(MIDFOLDER)/circTrain DNA $(RES)
	$(RSCRIPT) scripts/generate_cgr.R $(MIDFOLDER)/circTest DNA $(RES)

patches-all:
	$(PYTHON) scripts/utils/split_patch.py --infile lncTrain --res $(RES) --midfolder $(MIDFOLDER) --outfile converted_lncTrain
	$(PYTHON) scripts/utils/split_patch.py --infile lncTest --res $(RES) --midfolder $(MIDFOLDER) --outfile converted_lncTest
	$(PYTHON) scripts/utils/split_patch.py --infile miTrain --res $(RES) --midfolder $(MIDFOLDER) --outfile converted_miTrain
	$(PYTHON) scripts/utils/split_patch.py --infile miTest --res $(RES) --midfolder $(MIDFOLDER) --outfile converted_miTest
	$(PYTHON) scripts/utils/split_patch.py --infile circTrain --res $(RES) --midfolder $(MIDFOLDER) --outfile converted_circTrain
	$(PYTHON) scripts/utils/split_patch.py --infile circTest --res $(RES) --midfolder $(MIDFOLDER) --outfile converted_circTest

prep: cgr-all patches-all

train-lnc:
	$(PYTHON) training/train.py \
		--nepoch $(EPOCHS) \
		--midfolder $(MIDFOLDER) \
		--out results/models/model/model_lnc64 \
		--trainfile converted_lncTrain \
		--valfile converted_lncTest \
		--trainlabel label_converted_lncTrain \
		--vallabel label_converted_lncTest

train-mi:
	$(PYTHON) training/train.py \
		--nepoch $(EPOCHS) \
		--midfolder $(MIDFOLDER) \
		--out results/models/model/model_mi64 \
		--trainfile converted_miTrain \
		--valfile converted_miTest \
		--trainlabel label_converted_miTrain \
		--vallabel label_converted_miTest

train-circ:
	$(PYTHON) training/train.py \
		--nepoch $(EPOCHS) \
		--midfolder $(MIDFOLDER) \
		--out results/models/model/model_circ64 \
		--trainfile converted_circTrain \
		--valfile converted_circTest \
		--trainlabel label_converted_circTrain \
		--vallabel label_converted_circTest

train-all: train-lnc train-mi train-circ

all: prep train-all

clean-generated:
	rm -f $(MIDFOLDER)/lncTrain.txt
	rm -f $(MIDFOLDER)/lncTest.txt
	rm -f $(MIDFOLDER)/miTrain.txt
	rm -f $(MIDFOLDER)/miTest.txt
	rm -f $(MIDFOLDER)/circTrain.txt
	rm -f $(MIDFOLDER)/circTest.txt
	rm -f $(MIDFOLDER)/converted_lncTrain
	rm -f $(MIDFOLDER)/converted_lncTest
	rm -f $(MIDFOLDER)/converted_miTrain
	rm -f $(MIDFOLDER)/converted_miTest
	rm -f $(MIDFOLDER)/converted_circTrain
	rm -f $(MIDFOLDER)/converted_circTest
	rm -f $(MIDFOLDER)/label_converted_lncTrain
	rm -f $(MIDFOLDER)/label_converted_lncTest
	rm -f $(MIDFOLDER)/label_converted_miTrain
	rm -f $(MIDFOLDER)/label_converted_miTest
	rm -f $(MIDFOLDER)/label_converted_circTrain
	rm -f $(MIDFOLDER)/label_converted_circTest

clean-models:
	rm -f results/models/model/model_lnc64/transformer_binary.pth
	rm -f results/models/model/model_lnc64/label2int_binary.csv
	rm -f results/models/model/model_mi64/transformer_binary.pth
	rm -f results/models/model/model_mi64/label2int_binary.csv
	rm -f results/models/model/model_circ64/transformer_binary.pth
	rm -f results/models/model/model_circ64/label2int_binary.csv

clean: clean-generated clean-models
