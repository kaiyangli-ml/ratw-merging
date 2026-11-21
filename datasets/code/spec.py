"""How to fetch each of the 100 tasks (sources and revisions: DATASETS.md).
kind: hf     = stream a Hub dataset, write parquet shards (image bytes + int label)
      domainnet = one pass over wltjr1007/DomainNet, one output per domain
      medmnist  = official MedMNIST+ 224px npz from Zenodo record 10519652
      cassava   = official iCassava 2019 zip (the TFDS source), train/validation/test folders
keep: True = store original image bytes (the 20 FusionBench tasks, for comparability); False = shrink so the short
side is <= 256 (only when larger). self: only one split published -> per-item 80/20 split by a fixed hash.
cap: max train rows (only Wake-Vision)."""
STD = dict(keep=True)
W = "clip-benchmark/wds_"
S = {
    # FusionBench 20 (original bytes)
    "sun397": dict(hf="tanganke/sun397", **STD), "stanford_cars": dict(hf="tanganke/stanford_cars", **STD),
    "resisc45": dict(hf="tanganke/resisc45", **STD), "eurosat": dict(hf="tanganke/eurosat", **STD),
    "svhn": dict(hf="ufldl-stanford/svhn", config="cropped_digits", **STD), "gtsrb": dict(hf="tanganke/gtsrb", **STD),
    "mnist": dict(hf="ylecun/mnist", config="mnist", **STD), "dtd": dict(hf="tanganke/dtd", **STD),
    "oxford_flowers102": dict(hf="dpdl-benchmark/oxford_flowers102", **STD), "pcam": dict(hf="1aurent/PatchCamelyon", **STD),
    "fer2013": dict(hf=W + "fer2013", label="cls", **STD), "oxford_pets": dict(hf="timm/oxford-iiit-pet", **STD),
    "stl10": dict(hf="tanganke/stl10", **STD), "cifar100": dict(hf="uoft-cs/cifar100", config="cifar100", label="fine_label", **STD),
    "cifar10": dict(hf="uoft-cs/cifar10", config="plain_text", **STD), "food101": dict(hf="ethz/food101", test="validation", **STD),
    "fashion_mnist": dict(hf="zalando-datasets/fashion_mnist", config="fashion_mnist", **STD),
    "emnist_letters": dict(hf="tanganke/emnist_letters", config="emnist-letters", **STD),
    "kmnist": dict(hf="tanganke/kmnist", config="kmnist", **STD), "rendered_sst2": dict(hf=W + "renderedsst2", label="cls", **STD),
    # VTAB / ELEVATER (webdataset, label field cls)
    **{t: dict(hf=W + r, label="cls") for t, r in [
        ("caltech101", "vtab-caltech101"), ("fgvc_aircraft", "fgvc_aircraft"), ("country211", "country211"),
        ("clevr_count", "vtab-clevr_count_all"), ("clevr_distance", "vtab-clevr_closest_object_distance"), ("dmlab", "vtab-dmlab"),
        ("dsprites_orientation", "vtab-dsprites_label_orientation"), ("dsprites_location", "vtab-dsprites_label_x_position"),
        ("smallnorb_azimuth", "vtab-smallnorb_label_azimuth"),
        ("smallnorb_elevation", "vtab-smallnorb_label_elevation"), ("diabetic_retinopathy", "vtab-diabetic_retinopathy")]},
    "kitti_distance": dict(hf=W + "vtab-kitti_closest_vehicle_distance", label="cls", wds_files=True),
    "mit_indoor67": dict(kind="archive", hf="keremberke/indoor-scene-classification", files={"train": ["data/train.zip"], "val": ["data/valid.zip"], "test": ["data/test.zip"]}),
    "imagewoof": dict(hf="leandrodevai/imagewoof-320px-resplit", config="320px"),
    "tiny_imagenet": dict(hf="slegroux/tiny-imagenet-200-clean"), "caltech256": dict(hf="ilee0022/Caltech-256"),
    "intel_scenes": dict(hf="sfarrukhm/intel-image-classification"),
    "cub200": dict(hf="bentrevett/caltech-ucsd-birds-200-2011"), "stanford_dogs": dict(hf="amaye15/stanford-dogs"),
    "birds525": dict(kind="archive", hf="chriamue/bird-species-dataset", files={"train": ["data/train.tar.gz"], "val": ["data/valid.tar.gz"], "test": ["data/test.tar.gz"]}),
    "butterflies100": dict(hf="ManLuML/onmanifold-tfg-butterfly-benchmark", config="benchmark"),
    "fruits360": dict(hf="PedroSampaio/fruits-360"), "whu_rs19": dict(hf="jonathan-roberts1/WHU-RS19", self=True),  # replaces dvm_cars (that mirror is one car model only)
    "pokemon": dict(kind="archive", hf="fcakyon/pokemon-classification", files={"train": ["data/train.zip"], "val": ["data/valid.zip"], "test": ["data/test.zip"]}),
    "inat_wildflowers25": dict(hf="meganariley/inat-wildflowers-25"), "ip102_insects": dict(hf="EnmmmmOvO/insect-pest-dataset"),
    "vietnamese_food": dict(hf="TuyenTrungLe/vietnamese_food_images"), "indian_food": dict(hf="N16069/indian_food_images"),
    "food11": dict(hf="cv-talks/food-11"), "sports100": dict(kind="archive", hf="HES-XPLAIN/SportsImageClassification", files={"all": ["SportsImageClassification.zip"]}, split_dirs={"train": "train", "valid": "val", "test": "test"}),
    "beans": dict(hf="AI-Lab-Makerere/beans", label="labels"), "plantvillage": dict(hf="BrandonFors/Plant-Diseases-PlantVillage-Dataset"),
    "cassava": dict(kind="cassava"), "cotton_leaf": dict(hf="YaswanthReddy23/Cotton_leaf"),
    "tomato_leaf": dict(hf="wellCh4n/tomato-leaf-disease-image", test="validation"),
    "fruit_ripeness": dict(hf="darthraider/fruit-ripeness-detection-dataset"),
    **{t: dict(kind="medmnist") for t in ["dermamnist", "retinamnist", "breastmnist",
                                          "bloodmnist", "tissuemnist", "organamnist", "organcmnist", "organsmnist"]},
    "brain_tumor_mri": dict(hf="Simezu/brain-tumour-MRI-scan"), "alzheimer_mri": dict(hf="Falah/Alzheimer_MRI"),
    "chest_xray_covid": dict(hf="Ajay-user/pneumonia-detection-chest-xray"), "dermnet": dict(hf="exper1ment/dermnet"),
    "brain_hemorrhage": dict(hf="Ahmed-ibn-Harun/BrainHermorrhage"),
    "lc25000": dict(hf="Alejandro98/LC25000", label=("organ", "label")),
    "eeg_seizure_spectrogram": dict(hf="JLB-JLB/seizure_detection_224x224_raw_frequency"),
    "rsscn7": dict(hf="jonathan-roberts1/RSSCN7", self=True), "patternnet": dict(hf="blanchon/PatternNet", self=True),
    "uc_merced": dict(hf="blanchon/UC_Merced", self=True),
    **{f"domainnet_{d}": dict(kind="domainnet") for d in ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]},
    "usps": dict(hf="flwrlabs/usps"), "asl_hand_gestures": dict(hf="juanjodurillo/asl-hg"),
    "bangla_vs_assamese_script": dict(hf="anrikus/lexical_diff_bangla_assamese_v2"), "rvl_cdip": dict(hf="chainyo/rvl-cdip"),
    "galaxy10_decals": dict(hf="matthieulel/galaxy10_decals"), "human_action": dict(hf="Bingsu/Human_Action_Recognition", label="labels"),
    "yoga_poses": dict(hf="AdityasArsenal/Yoga-pose-Data-Set"),
    "fairface_age": dict(hf="HuggingFaceM4/FairFace", config="0.25", label="age", test="validation"),
    "wikiart_style": dict(hf="huggan/wikiart", label="style", self=True),
    "wonders_of_world": dict(hf="Saul08/wonders-of-world-classification"), "clothes": dict(hf="samokosik/clothes_simplifiedv2"),
    # 2026-09-30: rock_paper_scissors -> hagrid_gestures (its test hands are posed unlike train and validation)
    "hagrid_gestures": dict(kind="folders", hf="ntsrigaud/hagrid-subset", split_dirs={"train": "data/train", "val": "data/val", "test": "data/test"}),
    "deepfake_vs_real": dict(hf="itsLeen/deepfake_vs_real_image_detection"), "music_genre_spectrogram": dict(hf="ghermoso/egtzan_plus"),
    # chess_pieces replaces wildfire_smoke (its loading script pulls the data from an external site)
    "chess_pieces": dict(hf="S1M0N38/chess-cv-chessvision", test="validation"), 
    # football_players replaces waste_sorting (a non-image file inside that repo breaks decoding in `datasets`)
    "football_players": dict(hf="aaronqg/golden-foot-football-players"),
    "person_presence": dict(hf="Harvard-Edge/Wake-Vision", train="train_quality", label="person", cap=200_000),
    # 2026-09-30: replace pathmnist / octmnist / pneumoniamnist (their MedMNIST val is a random cut of train, the test a
    # separate source set, no patient ids to regroup by -> val does not track test)
    "colorectal_histology": dict(hf="dpdl-benchmark/colorectal_histology", self=True),
    "hyper_kvasir": dict(kind="archive", hf="sahilur/hyper-kvasir-labeled-images", files={"train": ["train.zip"], "val": ["valid.zip"], "test": ["test.zip"]}),
    "malaria_cells": dict(hf="dpdl-benchmark/malaria", self=True),
}
assert len(S) == 100, len(S)
TASKS = list(S)
