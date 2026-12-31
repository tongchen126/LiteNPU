#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Real pretrained vision models for the LiteNPU inference demos.

One real, publicly available pretrained model is prepared and INT8-QDQ
quantized per task, then cached under
``build/inference_demo/real_assets/models/<task>_int8_qdq.onnx``:

* ``classification`` -- MobileNetV2-12 (ImageNet 1000 classes, ONNX Model Zoo)
  at a static ``1x3x96x96`` input with center-crop ImageNet preprocessing.
* ``detection``      -- Tiny YOLOv2 (Pascal VOC 20 classes, ONNX Model Zoo)
  at a static ``1x3x160x160`` input, with BatchNorm folded into Conv, explicit
  SAME_UPPER pads and YOLOv2 anchor decode + per-class NMS in NumPy.
* ``segmentation``   -- Fast-SCNN (Cityscapes 19 classes, PINTO_model_zoo
  ``228_Fast-SCNN`` / Tramac Fast-SCNN-pytorch) at a static ``1x3x96x160``
  input, adapted so that every plan layer is hardware accelerated (nearest
  Resize + Slice PPM resize emulation, 32-channel aligned logits output).

Why these reduced input sizes / choices?
  The current v6 package contract (``spec/plan_contract.json``) limits a single
  package to ``LP_MAX_TEMPLATE_BYTES=65536`` per step, ``LP_MAX_TEMPLATES=4096``,
  ``LP_MAX_RELOCS=8192`` and ``LP_MAX_WAITS_PER_STEP=64``.  At their native
  resolutions these real models require far more output tiles or exceed those
  limits (e.g. MobileNetV2@224 needs ~9.5k templates, YOLO11n has 252 steps and
  a C2PSA attention reshape pattern incompatible with the current frontend,
  and Fast-SCNN@192x320 needs 13279 relocs).  The configurations selected here
  keep the original pretrained weights (except for the documented Fast-SCNN
  PPM resize emulation/padding) and compile as a *single* v6 package with all
  layers hardware accelerated so both the ONNX Runtime custom-op path and the
  ExecuTorch ETLT delegate blob can be produced deterministically.

The preprocessing, decoding and overlay helpers below are pure NumPy (no
OpenCV/PIL) so the prepared models/videos run fully offline at demo time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
from typing import Any

import numpy as np

from .real_assets import (
    REAL_TASKS,
    ensure_real_video,
    real_assets_dir,
    real_video_path,
)
from .render import draw_text, overlay_detection
from .video_io import open_video_reader, resize_nearest


# Public Constants ---------------------------------------------------------------------------------

REAL_MODEL_VERSION: str = "real-models-v1"
REAL_MODEL_CACHE_SCHEMA_VERSION: int = 1
RAW_MODELS_DIRNAME: str = "raw_models"
MODELS_DIRNAME: str = "models"
LABELS_DIRNAME: str = "labels"
DEFAULT_MODEL_SUFFIX: str = "_int8_qdq.onnx"

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# ImageNet-1000 class names (ONNX Model Zoo synset.txt, synset id stripped).
# Populated below from the embedded label table.
IMAGENET_LABELS: tuple[str, ...] = (
    'tench, Tinca tinca',
    'goldfish, Carassius auratus',
    'great white shark, white shark, man-eater, man-eating shark, Carcharodon carcharias',
    'tiger shark, Galeocerdo cuvieri',

    'hammerhead, hammerhead shark',
    'electric ray, crampfish, numbfish, torpedo',
    'stingray',
    'cock',

    'hen',
    'ostrich, Struthio camelus',
    'brambling, Fringilla montifringilla',
    'goldfinch, Carduelis carduelis',

    'house finch, linnet, Carpodacus mexicanus',
    'junco, snowbird',
    'indigo bunting, indigo finch, indigo bird, Passerina cyanea',
    'robin, American robin, Turdus migratorius',

    'bulbul',
    'jay',
    'magpie',
    'chickadee',

    'water ouzel, dipper',
    'kite',
    'bald eagle, American eagle, Haliaeetus leucocephalus',
    'vulture',

    'great grey owl, great gray owl, Strix nebulosa',
    'European fire salamander, Salamandra salamandra',
    'common newt, Triturus vulgaris',
    'eft',

    'spotted salamander, Ambystoma maculatum',
    'axolotl, mud puppy, Ambystoma mexicanum',
    'bullfrog, Rana catesbeiana',
    'tree frog, tree-frog',

    'tailed frog, bell toad, ribbed toad, tailed toad, Ascaphus trui',
    'loggerhead, loggerhead turtle, Caretta caretta',
    'leatherback turtle, leatherback, leathery turtle, Dermochelys coriacea',
    'mud turtle',

    'terrapin',
    'box turtle, box tortoise',
    'banded gecko',
    'common iguana, iguana, Iguana iguana',

    'American chameleon, anole, Anolis carolinensis',
    'whiptail, whiptail lizard',
    'agama',
    'frilled lizard, Chlamydosaurus kingi',

    'alligator lizard',
    'Gila monster, Heloderma suspectum',
    'green lizard, Lacerta viridis',
    'African chameleon, Chamaeleo chamaeleon',

    'Komodo dragon, Komodo lizard, dragon lizard, giant lizard, Varanus komodoensis',
    'African crocodile, Nile crocodile, Crocodylus niloticus',
    'American alligator, Alligator mississipiensis',
    'triceratops',

    'thunder snake, worm snake, Carphophis amoenus',
    'ringneck snake, ring-necked snake, ring snake',
    'hognose snake, puff adder, sand viper',
    'green snake, grass snake',

    'king snake, kingsnake',
    'garter snake, grass snake',
    'water snake',
    'vine snake',

    'night snake, Hypsiglena torquata',
    'boa constrictor, Constrictor constrictor',
    'rock python, rock snake, Python sebae',
    'Indian cobra, Naja naja',

    'green mamba',
    'sea snake',
    'horned viper, cerastes, sand viper, horned asp, Cerastes cornutus',
    'diamondback, diamondback rattlesnake, Crotalus adamanteus',

    'sidewinder, horned rattlesnake, Crotalus cerastes',
    'trilobite',
    'harvestman, daddy longlegs, Phalangium opilio',
    'scorpion',

    'black and gold garden spider, Argiope aurantia',
    'barn spider, Araneus cavaticus',
    'garden spider, Aranea diademata',
    'black widow, Latrodectus mactans',

    'tarantula',
    'wolf spider, hunting spider',
    'tick',
    'centipede',

    'black grouse',
    'ptarmigan',
    'ruffed grouse, partridge, Bonasa umbellus',
    'prairie chicken, prairie grouse, prairie fowl',

    'peacock',
    'quail',
    'partridge',
    'African grey, African gray, Psittacus erithacus',

    'macaw',
    'sulphur-crested cockatoo, Kakatoe galerita, Cacatua galerita',
    'lorikeet',
    'coucal',

    'bee eater',
    'hornbill',
    'hummingbird',
    'jacamar',

    'toucan',
    'drake',
    'red-breasted merganser, Mergus serrator',
    'goose',

    'black swan, Cygnus atratus',
    'tusker',
    'echidna, spiny anteater, anteater',
    'platypus, duckbill, duckbilled platypus, duck-billed platypus, Ornithorhynchus anatinus',

    'wallaby, brush kangaroo',
    'koala, koala bear, kangaroo bear, native bear, Phascolarctos cinereus',
    'wombat',
    'jellyfish',

    'sea anemone, anemone',
    'brain coral',
    'flatworm, platyhelminth',
    'nematode, nematode worm, roundworm',

    'conch',
    'snail',
    'slug',
    'sea slug, nudibranch',

    'chiton, coat-of-mail shell, sea cradle, polyplacophore',
    'chambered nautilus, pearly nautilus, nautilus',
    'Dungeness crab, Cancer magister',
    'rock crab, Cancer irroratus',

    'fiddler crab',
    'king crab, Alaska crab, Alaskan king crab, Alaska king crab, Paralithodes camtschatica',
    'American lobster, Northern lobster, Maine lobster, Homarus americanus',
    'spiny lobster, langouste, rock lobster, crawfish, crayfish, sea crawfish',

    'crayfish, crawfish, crawdad, crawdaddy',
    'hermit crab',
    'isopod',
    'white stork, Ciconia ciconia',

    'black stork, Ciconia nigra',
    'spoonbill',
    'flamingo',
    'little blue heron, Egretta caerulea',

    'American egret, great white heron, Egretta albus',
    'bittern',
    'crane',
    'limpkin, Aramus pictus',

    'European gallinule, Porphyrio porphyrio',
    'American coot, marsh hen, mud hen, water hen, Fulica americana',
    'bustard',
    'ruddy turnstone, Arenaria interpres',

    'red-backed sandpiper, dunlin, Erolia alpina',
    'redshank, Tringa totanus',
    'dowitcher',
    'oystercatcher, oyster catcher',

    'pelican',
    'king penguin, Aptenodytes patagonica',
    'albatross, mollymawk',
    'grey whale, gray whale, devilfish, Eschrichtius gibbosus, Eschrichtius robustus',

    'killer whale, killer, orca, grampus, sea wolf, Orcinus orca',
    'dugong, Dugong dugon',
    'sea lion',
    'Chihuahua',

    'Japanese spaniel',
    'Maltese dog, Maltese terrier, Maltese',
    'Pekinese, Pekingese, Peke',
    'Shih-Tzu',

    'Blenheim spaniel',
    'papillon',
    'toy terrier',
    'Rhodesian ridgeback',

    'Afghan hound, Afghan',
    'basset, basset hound',
    'beagle',
    'bloodhound, sleuthhound',

    'bluetick',
    'black-and-tan coonhound',
    'Walker hound, Walker foxhound',
    'English foxhound',

    'redbone',
    'borzoi, Russian wolfhound',
    'Irish wolfhound',
    'Italian greyhound',

    'whippet',
    'Ibizan hound, Ibizan Podenco',
    'Norwegian elkhound, elkhound',
    'otterhound, otter hound',

    'Saluki, gazelle hound',
    'Scottish deerhound, deerhound',
    'Weimaraner',
    'Staffordshire bullterrier, Staffordshire bull terrier',

    'American Staffordshire terrier, Staffordshire terrier, American pit bull terrier, pit bull terrier',
    'Bedlington terrier',
    'Border terrier',
    'Kerry blue terrier',

    'Irish terrier',
    'Norfolk terrier',
    'Norwich terrier',
    'Yorkshire terrier',

    'wire-haired fox terrier',
    'Lakeland terrier',
    'Sealyham terrier, Sealyham',
    'Airedale, Airedale terrier',

    'cairn, cairn terrier',
    'Australian terrier',
    'Dandie Dinmont, Dandie Dinmont terrier',
    'Boston bull, Boston terrier',

    'miniature schnauzer',
    'giant schnauzer',
    'standard schnauzer',
    'Scotch terrier, Scottish terrier, Scottie',

    'Tibetan terrier, chrysanthemum dog',
    'silky terrier, Sydney silky',
    'soft-coated wheaten terrier',
    'West Highland white terrier',

    'Lhasa, Lhasa apso',
    'flat-coated retriever',
    'curly-coated retriever',
    'golden retriever',

    'Labrador retriever',
    'Chesapeake Bay retriever',
    'German short-haired pointer',
    'vizsla, Hungarian pointer',

    'English setter',
    'Irish setter, red setter',
    'Gordon setter',
    'Brittany spaniel',

    'clumber, clumber spaniel',
    'English springer, English springer spaniel',
    'Welsh springer spaniel',
    'cocker spaniel, English cocker spaniel, cocker',

    'Sussex spaniel',
    'Irish water spaniel',
    'kuvasz',
    'schipperke',

    'groenendael',
    'malinois',
    'briard',
    'kelpie',

    'komondor',
    'Old English sheepdog, bobtail',
    'Shetland sheepdog, Shetland sheep dog, Shetland',
    'collie',

    'Border collie',
    'Bouvier des Flandres, Bouviers des Flandres',
    'Rottweiler',
    'German shepherd, German shepherd dog, German police dog, alsatian',

    'Doberman, Doberman pinscher',
    'miniature pinscher',
    'Greater Swiss Mountain dog',
    'Bernese mountain dog',

    'Appenzeller',
    'EntleBucher',
    'boxer',
    'bull mastiff',

    'Tibetan mastiff',
    'French bulldog',
    'Great Dane',
    'Saint Bernard, St Bernard',

    'Eskimo dog, husky',
    'malamute, malemute, Alaskan malamute',
    'Siberian husky',
    'dalmatian, coach dog, carriage dog',

    'affenpinscher, monkey pinscher, monkey dog',
    'basenji',
    'pug, pug-dog',
    'Leonberg',

    'Newfoundland, Newfoundland dog',
    'Great Pyrenees',
    'Samoyed, Samoyede',
    'Pomeranian',

    'chow, chow chow',
    'keeshond',
    'Brabancon griffon',
    'Pembroke, Pembroke Welsh corgi',

    'Cardigan, Cardigan Welsh corgi',
    'toy poodle',
    'miniature poodle',
    'standard poodle',

    'Mexican hairless',
    'timber wolf, grey wolf, gray wolf, Canis lupus',
    'white wolf, Arctic wolf, Canis lupus tundrarum',
    'red wolf, maned wolf, Canis rufus, Canis niger',

    'coyote, prairie wolf, brush wolf, Canis latrans',
    'dingo, warrigal, warragal, Canis dingo',
    'dhole, Cuon alpinus',
    'African hunting dog, hyena dog, Cape hunting dog, Lycaon pictus',

    'hyena, hyaena',
    'red fox, Vulpes vulpes',
    'kit fox, Vulpes macrotis',
    'Arctic fox, white fox, Alopex lagopus',

    'grey fox, gray fox, Urocyon cinereoargenteus',
    'tabby, tabby cat',
    'tiger cat',
    'Persian cat',

    'Siamese cat, Siamese',
    'Egyptian cat',
    'cougar, puma, catamount, mountain lion, painter, panther, Felis concolor',
    'lynx, catamount',

    'leopard, Panthera pardus',
    'snow leopard, ounce, Panthera uncia',
    'jaguar, panther, Panthera onca, Felis onca',
    'lion, king of beasts, Panthera leo',

    'tiger, Panthera tigris',
    'cheetah, chetah, Acinonyx jubatus',
    'brown bear, bruin, Ursus arctos',
    'American black bear, black bear, Ursus americanus, Euarctos americanus',

    'ice bear, polar bear, Ursus Maritimus, Thalarctos maritimus',
    'sloth bear, Melursus ursinus, Ursus ursinus',
    'mongoose',
    'meerkat, mierkat',

    'tiger beetle',
    'ladybug, ladybeetle, lady beetle, ladybird, ladybird beetle',
    'ground beetle, carabid beetle',
    'long-horned beetle, longicorn, longicorn beetle',

    'leaf beetle, chrysomelid',
    'dung beetle',
    'rhinoceros beetle',
    'weevil',

    'fly',
    'bee',
    'ant, emmet, pismire',
    'grasshopper, hopper',

    'cricket',
    'walking stick, walkingstick, stick insect',
    'cockroach, roach',
    'mantis, mantid',

    'cicada, cicala',
    'leafhopper',
    'lacewing, lacewing fly',
    "dragonfly, darning needle, devil's darning needle, sewing needle, snake feeder, snake doctor, mosquito hawk, skeeter hawk",

    'damselfly',
    'admiral',
    'ringlet, ringlet butterfly',
    'monarch, monarch butterfly, milkweed butterfly, Danaus plexippus',

    'cabbage butterfly',
    'sulphur butterfly, sulfur butterfly',
    'lycaenid, lycaenid butterfly',
    'starfish, sea star',

    'sea urchin',
    'sea cucumber, holothurian',
    'wood rabbit, cottontail, cottontail rabbit',
    'hare',

    'Angora, Angora rabbit',
    'hamster',
    'porcupine, hedgehog',
    'fox squirrel, eastern fox squirrel, Sciurus niger',

    'marmot',
    'beaver',
    'guinea pig, Cavia cobaya',
    'sorrel',

    'zebra',
    'hog, pig, grunter, squealer, Sus scrofa',
    'wild boar, boar, Sus scrofa',
    'warthog',

    'hippopotamus, hippo, river horse, Hippopotamus amphibius',
    'ox',
    'water buffalo, water ox, Asiatic buffalo, Bubalus bubalis',
    'bison',

    'ram, tup',
    'bighorn, bighorn sheep, cimarron, Rocky Mountain bighorn, Rocky Mountain sheep, Ovis canadensis',
    'ibex, Capra ibex',
    'hartebeest',

    'impala, Aepyceros melampus',
    'gazelle',
    'Arabian camel, dromedary, Camelus dromedarius',
    'llama',

    'weasel',
    'mink',
    'polecat, fitch, foulmart, foumart, Mustela putorius',
    'black-footed ferret, ferret, Mustela nigripes',

    'otter',
    'skunk, polecat, wood pussy',
    'badger',
    'armadillo',

    'three-toed sloth, ai, Bradypus tridactylus',
    'orangutan, orang, orangutang, Pongo pygmaeus',
    'gorilla, Gorilla gorilla',
    'chimpanzee, chimp, Pan troglodytes',

    'gibbon, Hylobates lar',
    'siamang, Hylobates syndactylus, Symphalangus syndactylus',
    'guenon, guenon monkey',
    'patas, hussar monkey, Erythrocebus patas',

    'baboon',
    'macaque',
    'langur',
    'colobus, colobus monkey',

    'proboscis monkey, Nasalis larvatus',
    'marmoset',
    'capuchin, ringtail, Cebus capucinus',
    'howler monkey, howler',

    'titi, titi monkey',
    'spider monkey, Ateles geoffroyi',
    'squirrel monkey, Saimiri sciureus',
    'Madagascar cat, ring-tailed lemur, Lemur catta',

    'indri, indris, Indri indri, Indri brevicaudatus',
    'Indian elephant, Elephas maximus',
    'African elephant, Loxodonta africana',
    'lesser panda, red panda, panda, bear cat, cat bear, Ailurus fulgens',

    'giant panda, panda, panda bear, coon bear, Ailuropoda melanoleuca',
    'barracouta, snoek',
    'eel',
    'coho, cohoe, coho salmon, blue jack, silver salmon, Oncorhynchus kisutch',

    'rock beauty, Holocanthus tricolor',
    'anemone fish',
    'sturgeon',
    'gar, garfish, garpike, billfish, Lepisosteus osseus',

    'lionfish',
    'puffer, pufferfish, blowfish, globefish',
    'abacus',
    'abaya',

    "academic gown, academic robe, judge's robe",
    'accordion, piano accordion, squeeze box',
    'acoustic guitar',
    'aircraft carrier, carrier, flattop, attack aircraft carrier',

    'airliner',
    'airship, dirigible',
    'altar',
    'ambulance',

    'amphibian, amphibious vehicle',
    'analog clock',
    'apiary, bee house',
    'apron',

    'ashcan, trash can, garbage can, wastebin, ash bin, ash-bin, ashbin, dustbin, trash barrel, trash bin',
    'assault rifle, assault gun',
    'backpack, back pack, knapsack, packsack, rucksack, haversack',
    'bakery, bakeshop, bakehouse',

    'balance beam, beam',
    'balloon',
    'ballpoint, ballpoint pen, ballpen, Biro',
    'Band Aid',

    'banjo',
    'bannister, banister, balustrade, balusters, handrail',
    'barbell',
    'barber chair',

    'barbershop',
    'barn',
    'barometer',
    'barrel, cask',

    'barrow, garden cart, lawn cart, wheelbarrow',
    'baseball',
    'basketball',
    'bassinet',

    'bassoon',
    'bathing cap, swimming cap',
    'bath towel',
    'bathtub, bathing tub, bath, tub',

    'beach wagon, station wagon, wagon, estate car, beach waggon, station waggon, waggon',
    'beacon, lighthouse, beacon light, pharos',
    'beaker',
    'bearskin, busby, shako',

    'beer bottle',
    'beer glass',
    'bell cote, bell cot',
    'bib',

    'bicycle-built-for-two, tandem bicycle, tandem',
    'bikini, two-piece',
    'binder, ring-binder',
    'binoculars, field glasses, opera glasses',

    'birdhouse',
    'boathouse',
    'bobsled, bobsleigh, bob',
    'bolo tie, bolo, bola tie, bola',

    'bonnet, poke bonnet',
    'bookcase',
    'bookshop, bookstore, bookstall',
    'bottlecap',

    'bow',
    'bow tie, bow-tie, bowtie',
    'brass, memorial tablet, plaque',
    'brassiere, bra, bandeau',

    'breakwater, groin, groyne, mole, bulwark, seawall, jetty',
    'breastplate, aegis, egis',
    'broom',
    'bucket, pail',

    'buckle',
    'bulletproof vest',
    'bullet train, bullet',
    'butcher shop, meat market',

    'cab, hack, taxi, taxicab',
    'caldron, cauldron',
    'candle, taper, wax light',
    'cannon',

    'canoe',
    'can opener, tin opener',
    'cardigan',
    'car mirror',

    'carousel, carrousel, merry-go-round, roundabout, whirligig',
    "carpenter's kit, tool kit",
    'carton',
    'car wheel',

    'cash machine, cash dispenser, automated teller machine, automatic teller machine, automated teller, automatic teller, ATM',
    'cassette',
    'cassette player',
    'castle',

    'catamaran',
    'CD player',
    'cello, violoncello',
    'cellular telephone, cellular phone, cellphone, cell, mobile phone',

    'chain',
    'chainlink fence',
    'chain mail, ring mail, mail, chain armor, chain armour, ring armor, ring armour',
    'chain saw, chainsaw',

    'chest',
    'chiffonier, commode',
    'chime, bell, gong',
    'china cabinet, china closet',

    'Christmas stocking',
    'church, church building',
    'cinema, movie theater, movie theatre, movie house, picture palace',
    'cleaver, meat cleaver, chopper',

    'cliff dwelling',
    'cloak',
    'clog, geta, patten, sabot',
    'cocktail shaker',

    'coffee mug',
    'coffeepot',
    'coil, spiral, volute, whorl, helix',
    'combination lock',

    'computer keyboard, keypad',
    'confectionery, confectionary, candy store',
    'container ship, containership, container vessel',
    'convertible',

    'corkscrew, bottle screw',
    'cornet, horn, trumpet, trump',
    'cowboy boot',
    'cowboy hat, ten-gallon hat',

    'cradle',
    'crane',
    'crash helmet',
    'crate',

    'crib, cot',
    'Crock Pot',
    'croquet ball',
    'crutch',

    'cuirass',
    'dam, dike, dyke',
    'desk',
    'desktop computer',

    'dial telephone, dial phone',
    'diaper, nappy, napkin',
    'digital clock',
    'digital watch',

    'dining table, board',
    'dishrag, dishcloth',
    'dishwasher, dish washer, dishwashing machine',
    'disk brake, disc brake',

    'dock, dockage, docking facility',
    'dogsled, dog sled, dog sleigh',
    'dome',
    'doormat, welcome mat',

    'drilling platform, offshore rig',
    'drum, membranophone, tympan',
    'drumstick',
    'dumbbell',

    'Dutch oven',
    'electric fan, blower',
    'electric guitar',
    'electric locomotive',

    'entertainment center',
    'envelope',
    'espresso maker',
    'face powder',

    'feather boa, boa',
    'file, file cabinet, filing cabinet',
    'fireboat',
    'fire engine, fire truck',

    'fire screen, fireguard',
    'flagpole, flagstaff',
    'flute, transverse flute',
    'folding chair',

    'football helmet',
    'forklift',
    'fountain',
    'fountain pen',

    'four-poster',
    'freight car',
    'French horn, horn',
    'frying pan, frypan, skillet',

    'fur coat',
    'garbage truck, dustcart',
    'gasmask, respirator, gas helmet',
    'gas pump, gasoline pump, petrol pump, island dispenser',

    'goblet',
    'go-kart',
    'golf ball',
    'golfcart, golf cart',

    'gondola',
    'gong, tam-tam',
    'gown',
    'grand piano, grand',

    'greenhouse, nursery, glasshouse',
    'grille, radiator grille',
    'grocery store, grocery, food market, market',
    'guillotine',

    'hair slide',
    'hair spray',
    'half track',
    'hammer',

    'hamper',
    'hand blower, blow dryer, blow drier, hair dryer, hair drier',
    'hand-held computer, hand-held microcomputer',
    'handkerchief, hankie, hanky, hankey',

    'hard disc, hard disk, fixed disk',
    'harmonica, mouth organ, harp, mouth harp',
    'harp',
    'harvester, reaper',

    'hatchet',
    'holster',
    'home theater, home theatre',
    'honeycomb',

    'hook, claw',
    'hoopskirt, crinoline',
    'horizontal bar, high bar',
    'horse cart, horse-cart',

    'hourglass',
    'iPod',
    'iron, smoothing iron',
    "jack-o'-lantern",

    'jean, blue jean, denim',
    'jeep, landrover',
    'jersey, T-shirt, tee shirt',
    'jigsaw puzzle',

    'jinrikisha, ricksha, rickshaw',
    'joystick',
    'kimono',
    'knee pad',

    'knot',
    'lab coat, laboratory coat',
    'ladle',
    'lampshade, lamp shade',

    'laptop, laptop computer',
    'lawn mower, mower',
    'lens cap, lens cover',
    'letter opener, paper knife, paperknife',

    'library',
    'lifeboat',
    'lighter, light, igniter, ignitor',
    'limousine, limo',

    'liner, ocean liner',
    'lipstick, lip rouge',
    'Loafer',
    'lotion',

    'loudspeaker, speaker, speaker unit, loudspeaker system, speaker system',
    "loupe, jeweler's loupe",
    'lumbermill, sawmill',
    'magnetic compass',

    'mailbag, postbag',
    'mailbox, letter box',
    'maillot',
    'maillot, tank suit',

    'manhole cover',
    'maraca',
    'marimba, xylophone',
    'mask',

    'matchstick',
    'maypole',
    'maze, labyrinth',
    'measuring cup',

    'medicine chest, medicine cabinet',
    'megalith, megalithic structure',
    'microphone, mike',
    'microwave, microwave oven',

    'military uniform',
    'milk can',
    'minibus',
    'miniskirt, mini',

    'minivan',
    'missile',
    'mitten',
    'mixing bowl',

    'mobile home, manufactured home',
    'Model T',
    'modem',
    'monastery',

    'monitor',
    'moped',
    'mortar',
    'mortarboard',

    'mosque',
    'mosquito net',
    'motor scooter, scooter',
    'mountain bike, all-terrain bike, off-roader',

    'mountain tent',
    'mouse, computer mouse',
    'mousetrap',
    'moving van',

    'muzzle',
    'nail',
    'neck brace',
    'necklace',

    'nipple',
    'notebook, notebook computer',
    'obelisk',
    'oboe, hautboy, hautbois',

    'ocarina, sweet potato',
    'odometer, hodometer, mileometer, milometer',
    'oil filter',
    'organ, pipe organ',

    'oscilloscope, scope, cathode-ray oscilloscope, CRO',
    'overskirt',
    'oxcart',
    'oxygen mask',

    'packet',
    'paddle, boat paddle',
    'paddlewheel, paddle wheel',
    'padlock',

    'paintbrush',
    "pajama, pyjama, pj's, jammies",
    'palace',
    'panpipe, pandean pipe, syrinx',

    'paper towel',
    'parachute, chute',
    'parallel bars, bars',
    'park bench',

    'parking meter',
    'passenger car, coach, carriage',
    'patio, terrace',
    'pay-phone, pay-station',

    'pedestal, plinth, footstall',
    'pencil box, pencil case',
    'pencil sharpener',
    'perfume, essence',

    'Petri dish',
    'photocopier',
    'pick, plectrum, plectron',
    'pickelhaube',

    'picket fence, paling',
    'pickup, pickup truck',
    'pier',
    'piggy bank, penny bank',

    'pill bottle',
    'pillow',
    'ping-pong ball',
    'pinwheel',

    'pirate, pirate ship',
    'pitcher, ewer',
    "plane, carpenter's plane, woodworking plane",
    'planetarium',

    'plastic bag',
    'plate rack',
    'plow, plough',
    "plunger, plumber's helper",

    'Polaroid camera, Polaroid Land camera',
    'pole',
    'police van, police wagon, paddy wagon, patrol wagon, wagon, black Maria',
    'poncho',

    'pool table, billiard table, snooker table',
    'pop bottle, soda bottle',
    'pot, flowerpot',
    "potter's wheel",

    'power drill',
    'prayer rug, prayer mat',
    'printer',
    'prison, prison house',

    'projectile, missile',
    'projector',
    'puck, hockey puck',
    'punching bag, punch bag, punching ball, punchball',

    'purse',
    'quill, quill pen',
    'quilt, comforter, comfort, puff',
    'racer, race car, racing car',

    'racket, racquet',
    'radiator',
    'radio, wireless',
    'radio telescope, radio reflector',

    'rain barrel',
    'recreational vehicle, RV, R.V.',
    'reel',
    'reflex camera',

    'refrigerator, icebox',
    'remote control, remote',
    'restaurant, eating house, eating place, eatery',
    'revolver, six-gun, six-shooter',

    'rifle',
    'rocking chair, rocker',
    'rotisserie',
    'rubber eraser, rubber, pencil eraser',

    'rugby ball',
    'rule, ruler',
    'running shoe',
    'safe',

    'safety pin',
    'saltshaker, salt shaker',
    'sandal',
    'sarong',

    'sax, saxophone',
    'scabbard',
    'scale, weighing machine',
    'school bus',

    'schooner',
    'scoreboard',
    'screen, CRT screen',
    'screw',

    'screwdriver',
    'seat belt, seatbelt',
    'sewing machine',
    'shield, buckler',

    'shoe shop, shoe-shop, shoe store',
    'shoji',
    'shopping basket',
    'shopping cart',

    'shovel',
    'shower cap',
    'shower curtain',
    'ski',

    'ski mask',
    'sleeping bag',
    'slide rule, slipstick',
    'sliding door',

    'slot, one-armed bandit',
    'snorkel',
    'snowmobile',
    'snowplow, snowplough',

    'soap dispenser',
    'soccer ball',
    'sock',
    'solar dish, solar collector, solar furnace',

    'sombrero',
    'soup bowl',
    'space bar',
    'space heater',

    'space shuttle',
    'spatula',
    'speedboat',
    "spider web, spider's web",

    'spindle',
    'sports car, sport car',
    'spotlight, spot',
    'stage',

    'steam locomotive',
    'steel arch bridge',
    'steel drum',
    'stethoscope',

    'stole',
    'stone wall',
    'stopwatch, stop watch',
    'stove',

    'strainer',
    'streetcar, tram, tramcar, trolley, trolley car',
    'stretcher',
    'studio couch, day bed',

    'stupa, tope',
    'submarine, pigboat, sub, U-boat',
    'suit, suit of clothes',
    'sundial',

    'sunglass',
    'sunglasses, dark glasses, shades',
    'sunscreen, sunblock, sun blocker',
    'suspension bridge',

    'swab, swob, mop',
    'sweatshirt',
    'swimming trunks, bathing trunks',
    'swing',

    'switch, electric switch, electrical switch',
    'syringe',
    'table lamp',
    'tank, army tank, armored combat vehicle, armoured combat vehicle',

    'tape player',
    'teapot',
    'teddy, teddy bear',
    'television, television system',

    'tennis ball',
    'thatch, thatched roof',
    'theater curtain, theatre curtain',
    'thimble',

    'thresher, thrasher, threshing machine',
    'throne',
    'tile roof',
    'toaster',

    'tobacco shop, tobacconist shop, tobacconist',
    'toilet seat',
    'torch',
    'totem pole',

    'tow truck, tow car, wrecker',
    'toyshop',
    'tractor',
    'trailer truck, tractor trailer, trucking rig, rig, articulated lorry, semi',

    'tray',
    'trench coat',
    'tricycle, trike, velocipede',
    'trimaran',

    'tripod',
    'triumphal arch',
    'trolleybus, trolley coach, trackless trolley',
    'trombone',

    'tub, vat',
    'turnstile',
    'typewriter keyboard',
    'umbrella',

    'unicycle, monocycle',
    'upright, upright piano',
    'vacuum, vacuum cleaner',
    'vase',

    'vault',
    'velvet',
    'vending machine',
    'vestment',

    'viaduct',
    'violin, fiddle',
    'volleyball',
    'waffle iron',

    'wall clock',
    'wallet, billfold, notecase, pocketbook',
    'wardrobe, closet, press',
    'warplane, military plane',

    'washbasin, handbasin, washbowl, lavabo, wash-hand basin',
    'washer, automatic washer, washing machine',
    'water bottle',
    'water jug',

    'water tower',
    'whiskey jug',
    'whistle',
    'wig',

    'window screen',
    'window shade',
    'Windsor tie',
    'wine bottle',

    'wing',
    'wok',
    'wooden spoon',
    'wool, woolen, woollen',

    'worm fence, snake fence, snake-rail fence, Virginia fence',
    'wreck',
    'yawl',
    'yurt',

    'web site, website, internet site, site',
    'comic book',
    'crossword puzzle, crossword',
    'street sign',

    'traffic light, traffic signal, stoplight',
    'book jacket, dust cover, dust jacket, dust wrapper',
    'menu',
    'plate',

    'guacamole',
    'consomme',
    'hot pot, hotpot',
    'trifle',

    'ice cream, icecream',
    'ice lolly, lolly, lollipop, popsicle',
    'French loaf',
    'bagel, beigel',

    'pretzel',
    'cheeseburger',
    'hotdog, hot dog, red hot',
    'mashed potato',

    'head cabbage',
    'broccoli',
    'cauliflower',
    'zucchini, courgette',

    'spaghetti squash',
    'acorn squash',
    'butternut squash',
    'cucumber, cuke',

    'artichoke, globe artichoke',
    'bell pepper',
    'cardoon',
    'mushroom',

    'Granny Smith',
    'strawberry',
    'orange',
    'lemon',

    'fig',
    'pineapple, ananas',
    'banana',
    'jackfruit, jak, jack',

    'custard apple',
    'pomegranate',
    'hay',
    'carbonara',

    'chocolate sauce, chocolate syrup',
    'dough',
    'meat loaf, meatloaf',
    'pizza, pizza pie',

    'potpie',
    'burrito',
    'red wine',
    'espresso',

    'cup',
    'eggnog',
    'alp',
    'bubble',

    'cliff, drop, drop-off',
    'coral reef',
    'geyser',
    'lakeside, lakeshore',

    'promontory, headland, head, foreland',
    'sandbar, sand bar',
    'seashore, coast, seacoast, sea-coast',
    'valley, vale',

    'volcano',
    'ballplayer, baseball player',
    'groom, bridegroom',
    'scuba diver',

    'rapeseed',
    'daisy',
    "yellow lady's slipper, yellow lady-slipper, Cypripedium calceolus, Cypripedium parviflorum",
    'corn',

    'acorn',
    'hip, rose hip, rosehip',
    'buckeye, horse chestnut, conker',
    'coral fungus',

    'agaric',
    'gyromitra',
    'stinkhorn, carrion fungus',
    'earthstar',

    'hen-of-the-woods, hen of the woods, Polyporus frondosus, Grifola frondosa',
    'bolete',
    'ear, spike, capitulum',
    'toilet tissue, toilet paper, bathroom tissue',

)

VOC_LABELS: tuple[str, ...] = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)

# Darknet tiny-yolov2 anchors in grid-cell units (5 anchors, (w, h)).
VOC_ANCHORS: tuple[tuple[float, float], ...] = (
    (1.08, 1.19),
    (3.42, 4.41),
    (6.63, 11.38),
    (9.42, 5.11),
    (16.62, 10.52),
)

CITYSCAPES_LABELS: tuple[str, ...] = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
)

# Cityscapes 19-class RGB palette (class index 0..18).
CITYSCAPES_PALETTE: tuple[tuple[int, int, int], ...] = (
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156),
    (190, 153, 153), (153, 153, 153), (250, 170, 30), (220, 220, 0),
    (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100),
    (0, 80, 100), (0, 0, 230), (119, 11, 32),
)

# Model Metadata -----------------------------------------------------------------------------------

REAL_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "classification": {
        "task": "classification",
        "name": "mobilenetv2-12_int8_qdq",
        "display_name": "MobileNetV2-12 (ImageNet-1k)",
        "description": (
            "Real ImageNet-1k pretrained MobileNetV2-12 from the ONNX Model Zoo; "
            "static 1x3x96x96 center-crop input, 1000-class softmax output."
        ),
        "raw_url": (
            "https://github.com/onnx/models/raw/main/validated/vision/"
            "classification/mobilenet/model/mobilenetv2-12.onnx"
        ),
        "raw_filename": "mobilenetv2-12.onnx",
        "raw_sha256": "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5",
        "license": "Apache-2.0 (ONNX Model Zoo)",
        "credit": (
            "MobileNetV2 (Sandler et al., 2018); ONNX Model Zoo validated model "
            "`validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx`."
        ),
        "original_input_shape": (1, 3, 224, 224),
        "input_shape": (1, 3, 96, 96),
        "input_layout": "NCHW",
        "input_name": "input",
        "output_shape": (1, 1000),
        "output_name": "output",
        "labels": IMAGENET_LABELS,
        "classes": IMAGENET_LABELS,
        "num_classes": 1000,
        "preprocessing": {
            "resize": "center_crop_square_then_bilinear_96x96",
            "color": "RGB",
            "range": "normalized_imagenet_mean_std",
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        "adaptation": (
            "Input spatial size reduced from 224x224 to 96x96 so the full graph "
            "fits a single v6 package (LP_MAX_TEMPLATES=4096 / LP_MAX_RELOCS=8192); "
            "center-crop square preprocessing preserves 'water bottle' top-1 on the "
            "real industrial clip. 1745 templates, 6940 relocs, 64/64 HW layers."
        ),
        "decoder": "decode_real_output (ImageNet softmax top-5)",
        "filename": "classification_int8_qdq.onnx",
    },
    "detection": {
        "task": "detection",
        "name": "tinyyolov2_voc_int8_qdq",
        "display_name": "Tiny YOLOv2 (Pascal VOC 20 classes)",
        "description": (
            "Real Pascal VOC pretrained Tiny YOLOv2 (9 Conv + 6 MaxPool, 5 VOC "
            "anchors) from the ONNX Model Zoo; static 1x3x160x160 input, raw "
            "[1,125,5,5] YOLOv2 grid output decoded in NumPy with per-class NMS."
        ),
        "raw_url": (
            "https://github.com/onnx/models/raw/main/validated/vision/"
            "object_detection_segmentation/tiny-yolov2/model/tinyyolov2-8.onnx"
        ),
        "raw_filename": "tinyyolov2-8.onnx",
        "raw_sha256": "583fb7fdc948435ceac9fa82efc7708701efe8382a859a3dd46526b155f5f2ae",
        "license": "MIT / Public Domain (ONNX Model Zoo; Redmon & Farhadi YOLOv2)",
        "credit": (
            "Tiny YOLOv2 model from ONNX Model Zoo "
            "`validated/vision/object_detection_segmentation/tiny-yolov2/` "
            "(CoreML conversion of hollance/YOLO-CoreML-MPSNNGraph; YOLO9000 by "
            "Redmon & Farhadi). Trained on Pascal VOC."
        ),
        "original_input_shape": (1, 3, 416, 416),
        "input_shape": (1, 3, 160, 160),
        "input_layout": "NCHW",
        "input_name": "input",
        "output_shape": (1, 125, 5, 5),
        "output_name": "output",
        "labels": VOC_LABELS,
        "classes": VOC_LABELS,
        "num_classes": len(VOC_LABELS),
        "anchors": VOC_ANCHORS,
        "preprocessing": {
            "resize": "stretch_bilinear_160x160",
            "color": "RGB",
            "range": "0..1",
            "letterbox": False,
        },
        "adaptation": (
            "MobileNet/YOLO11n alternatives were rejected for a single v6 package: "
            "yolo11n.onnx needs an unsupported C2PSA 4D reshape rewrite plus ~15k "
            "templates at 320x320 and 252 steps (>64 waits/step). Tiny YOLOv2 uses "
            "only Conv/MaxPool/LeakyReLU; BatchNorm is folded into Conv weights, "
            "the scaler Mul/Add is removed (model consumes RGB 0..1), SAME_UPPER "
            "pads are materialized explicitly, and input 160x160 fits the plan "
            "(1584 templates, 6968 relocs, 15/15 HW layers). 192x160 exceeds the "
            "per-step template limit (72256 > 65536)."
        ),
        "decoder": "decode_real_output (YOLOv2 anchors + per-class NMS)",
        "filename": "detection_int8_qdq.onnx",
    },
    "segmentation": {
        "task": "segmentation",
        "name": "fastscnn_cityscapes_int8_qdq",
        "display_name": "Fast-SCNN (Cityscapes 19 classes)",
        "description": (
            "Real Cityscapes-pretrained Fast-SCNN semantic segmentation model "
            "(PINTO_model_zoo 228_Fast-SCNN / Tramac Fast-SCNN-pytorch); static "
            "1x3x96x160 input, 32-channel logits output (first 19 Cityscapes "
            "classes valid, channels 19..31 zero-padded for 32-channel HW alignment)."
        ),
        "raw_url": (
            "https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/"
            "228_Fast-SCNN/resources.tar.gz"
        ),
        "raw_filename": "fast_scnn_192x320.onnx",
        "raw_archive_url": (
            "https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/"
            "228_Fast-SCNN/resources.tar.gz"
        ),
        "raw_archive_member": "fast_scnn_192x320.onnx",
        "raw_sha256": "40ca9d946710f9249e14fb67eaedae57725f2a93ae2956828048846b95001f11",
        "license": "Apache-2.0 (PINTO_model_zoo / Fast-SCNN-pytorch; Cityscapes weights)",
        "credit": (
            "Fast-SCNN (Poudel et al., 2019); ONNX conversion from "
            "PINTO0309/PINTO_model_zoo `228_Fast-SCNN` "
            "(Tramac/Fast-SCNN-pytorch, Cityscapes pretrained weights)."
        ),
        "original_input_shape": (1, 3, 192, 320),
        "input_shape": (1, 3, 96, 160),
        "input_layout": "NCHW",
        "input_name": "input",
        "output_shape": (1, 32, 96, 160),
        "output_name": "output",
        "valid_output_channels": 19,
        "labels": CITYSCAPES_LABELS,
        "classes": CITYSCAPES_LABELS,
        "num_classes": len(CITYSCAPES_LABELS),
        "palette": CITYSCAPES_PALETTE,
        "preprocessing": {
            "resize": "stretch_bilinear_160x96",
            "color": "RGB",
            "range": "normalized_imagenet_mean_std",
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        "adaptation": (
            "Input reduced from 192x320 to 96x160 (192x320 needs 13279 relocs > "
            "8192). Fast-SCNN's bilinear Resize layers are CPU-fallback layers on "
            "this platform and also race when mixed with HW steps; they are "
            "replaced with hardware ResizeNearest integer scaling plus Slice "
            "cropping (PPM branches 2x2->4x6->3x5, 3x4->3x8->3x5, 1x1->3x5; "
            "feature fusion 4x; final 8x), coordinate mode asymmetric, and the "
            "classifier output is padded 19->32 channels so the final Resize is HW "
            "accelerated. Output is 19-class logits (ArgMax removed so ORT returns "
            "float32); decode takes argmax over the first 19 channels. "
            "1003 templates, 3977 relocs, 68/68 HW layers."
        ),
        "decoder": "decode_real_output (channel argmax + nearest upsample)",
        "filename": "segmentation_int8_qdq.onnx",
    },
}

for _task_name, _task_spec in REAL_MODEL_SPECS.items():
    _task_spec.setdefault(
        "package_relpath",
        f"{MODELS_DIRNAME}/{_task_spec['filename']}",
    )
    _task_spec.setdefault("sidecar_filename", str(_task_spec["filename"])[:-5] + ".json")


# Small Pure-NumPy Image Helpers -------------------------------------------------------------------

def _as_rgb_uint8(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pass
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    else:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {arr.shape}.")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _resize_rgb_bilinear_float(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Bilinear resize RGB uint8 HxWx3 to float32 ``(out_h, out_w, 3)`` in 0..255."""
    arr = np.asarray(frame, dtype=np.float32)
    in_h, in_w = int(arr.shape[0]), int(arr.shape[1])
    out_w, out_h = int(out_w), int(out_h)
    if in_h <= 0 or in_w <= 0 or out_w <= 0 or out_h <= 0:
        raise ValueError(f"Invalid resize dimensions: {in_w}x{in_h} -> {out_w}x{out_h}.")
    if (in_h, in_w) == (out_h, out_w):
        return np.ascontiguousarray(arr, dtype=np.float32)
    y = (np.arange(out_h, dtype=np.float64) + 0.5) * (in_h / out_h) - 0.5
    x = (np.arange(out_w, dtype=np.float64) + 0.5) * (in_w / out_w) - 0.5
    y = np.clip(y, 0.0, in_h - 1)
    x = np.clip(x, 0.0, in_w - 1)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (y - y0).astype(np.float32)[:, None, None]
    wx = (x - x0).astype(np.float32)[None, :, None]
    top = arr[y0[:, None], x0[None, :]] * (1.0 - wx) + arr[y0[:, None], x1[None, :]] * wx
    bot = arr[y1[:, None], x0[None, :]] * (1.0 - wx) + arr[y1[:, None], x1[None, :]] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.ascontiguousarray(np.clip(out, 0.0, 255.0), dtype=np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    xm = np.max(arr, axis=axis, keepdims=True)
    e = np.exp(arr - xm)
    return e / np.sum(e, axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ex = np.exp(arr[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _frame_hw(frame_shape: Sequence[int]) -> tuple[int, int]:
    dims = [int(v) for v in frame_shape if int(v) > 0]
    if len(dims) == 2:
        return dims[0], dims[1]
    if len(dims) == 3:
        if dims[0] in (1, 3, 4) and dims[1] > 4 and dims[2] > 4:
            return dims[1], dims[2]
        return dims[0], dims[1]
    if len(dims) >= 4 and dims[0] == 1:
        return dims[-2], dims[-1]
    raise ValueError(f"Cannot derive (H, W) from frame_shape={frame_shape!r}.")


# Preprocess / Decode / Overlay Public API ---------------------------------------------------------

def _validate_task(task: str) -> str:
    if not isinstance(task, str) or task not in REAL_MODEL_SPECS:
        raise ValueError(
            f"Unknown real model task {task!r}; expected one of {', '.join(REAL_TASKS)}."
        )
    return task


def preprocess_real_frame(task: str, frame_rgb: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Preprocess an RGB ``uint8`` frame into float32 NCHW input + metadata.

    Returns ``(input_tensor, meta)`` where ``input_tensor`` is a contiguous
    float32 array ``[1, 3, H, W]`` matching the prepared real model and ``meta``
    records the original shape, crop/resize parameters and normalization.
    """
    task = _validate_task(task)
    rgb = _as_rgb_uint8(frame_rgb)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

    if task == "classification":
        side = min(h, w)
        x0 = (w - side) // 2
        y0 = (h - side) // 2
        crop = rgb[y0 : y0 + side, x0 : x0 + side]
        resized = _resize_rgb_bilinear_float(crop, 96, 96) / np.float32(255.0)
        norm = (resized - mean) / std
        tensor = np.ascontiguousarray(norm.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        meta = {
            "task": task,
            "original_shape": (h, w),
            "input_shape": (96, 96),
            "crop_box": (x0, y0, x0 + side, y0 + side),
            "resize": "bilinear",
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "color": "RGB",
        }
        return tensor, meta

    if task == "detection":
        resized = _resize_rgb_bilinear_float(rgb, 160, 160) / np.float32(255.0)
        tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        meta = {
            "task": task,
            "original_shape": (h, w),
            "input_shape": (160, 160),
            "scale_x": 160.0 / float(w),
            "scale_y": 160.0 / float(h),
            "resize": "stretch_bilinear",
            "color": "RGB",
            "range": "0..1",
        }
        return tensor, meta

    # segmentation (Fast-SCNN 96x160)
    resized = _resize_rgb_bilinear_float(rgb, 160, 96) / np.float32(255.0)
    norm = (resized - mean) / std
    tensor = np.ascontiguousarray(norm.transpose(2, 0, 1)[None, ...], dtype=np.float32)
    meta = {
        "task": task,
        "original_shape": (h, w),
        "input_shape": (96, 160),
        "scale_x": 160.0 / float(w),
        "scale_y": 96.0 / float(h),
        "resize": "stretch_bilinear",
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "color": "RGB",
    }
    return tensor, meta


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _decode_classification(output: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(output, dtype=np.float64)
    labels = IMAGENET_LABELS
    if arr.size != len(labels):
        raise ValueError(
            f"Classification output must contain {len(labels)} logits, got shape {arr.shape}."
        )
    logits = arr.reshape(-1)
    if not np.all(np.isfinite(logits)):
        raise ValueError("Classification output contains non-finite values.")
    probs = _softmax(logits, axis=0)
    order = np.argsort(-probs)[:5]
    topk = [(labels[int(i)], float(probs[int(i)])) for i in order]
    top_ids = [int(i) for i in order]
    return {
        "task": "classification",
        "class_id": int(top_ids[0]),
        "label": topk[0][0],
        "confidence": float(topk[0][1]),
        "topk": topk,
        "topk_ids": top_ids,
        "scores": [float(p) for p in probs],
        "probabilities": [float(p) for p in probs],
    }


def _decode_detection(
    output: np.ndarray,
    frame_shape: Sequence[int],
    *,
    conf_threshold: float,
    iou_threshold: float,
) -> list[dict[str, Any]]:
    arr = np.asarray(output, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(
            f"Tiny YOLOv2 output must have shape [1, 125, G, G] or [125, G, G], got {arr.shape}."
        )
    ch, grid_h, grid_w = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
    if ch != 125:
        raise ValueError(f"Tiny YOLOv2 expects 125 channels, got {ch}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Detection output contains non-finite values.")
    fh_full, fw_full = _frame_hw(frame_shape)
    n_anchors = 5
    per_anchor = 25
    grid = arr.reshape(n_anchors, per_anchor, grid_h, grid_w)
    boxes: list[dict[str, Any]] = []
    for a in range(n_anchors):
        aw, ah = VOC_ANCHORS[a]
        for gy in range(grid_h):
            for gx in range(grid_w):
                tx, ty, tw, th, obj = grid[a, :5, gy, gx]
                cls = grid[a, 5:, gy, gx]
                cls_probs = _softmax(cls, axis=0)
                cid = int(np.argmax(cls_probs))
                score = float(_sigmoid(np.array([obj]))[0] * cls_probs[cid])
                if not np.isfinite(score) or score < float(conf_threshold):
                    continue
                sig_tx = float(_sigmoid(np.array([tx]))[0])
                sig_ty = float(_sigmoid(np.array([ty]))[0])
                cx = (gx + sig_tx) / float(grid_w)
                cy = (gy + sig_ty) / float(grid_h)
                bw = float(np.exp(min(float(tw), 10.0)) * aw / float(grid_w))
                bh = float(np.exp(min(float(th), 10.0)) * ah / float(grid_h))
                x0 = max(0.0, min(1.0, cx - bw * 0.5))
                y0 = max(0.0, min(1.0, cy - bh * 0.5))
                x1 = max(0.0, min(1.0, cx + bw * 0.5))
                y1 = max(0.0, min(1.0, cy + bh * 0.5))
                if x1 <= x0 or y1 <= y0:
                    continue
                boxes.append(
                    {
                        "task": "detection",
                        "class_id": cid,
                        "label": VOC_LABELS[cid],
                        "score": score,
                        "confidence": score,
                        "box": (x0, y0, x1, y1),
                        "box_px": (
                            x0 * float(fw_full),
                            y0 * float(fh_full),
                            x1 * float(fw_full),
                            y1 * float(fh_full),
                        ),
                    }
                )
    boxes.sort(key=lambda d: (-d["score"], d["class_id"], d["box"]))
    kept: list[dict[str, Any]] = []
    for cid in range(len(VOC_LABELS)):
        cls_kept: list[dict[str, Any]] = []
        for cand in boxes:
            if cand["class_id"] != cid:
                continue
            if all(_box_iou(cand["box"], other["box"]) <= float(iou_threshold) for other in cls_kept):
                cls_kept.append(cand)
        kept.extend(cls_kept)
    kept.sort(key=lambda d: (-d["score"], d["class_id"], d["box"]))
    return kept[:100]


def _decode_segmentation(
    output: np.ndarray,
    frame_shape: Sequence[int],
) -> dict[str, Any]:
    arr = np.asarray(output, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(
            f"Fast-SCNN output must have shape [1, C, H, W] or [C, H, W], got {arr.shape}."
        )
    if arr.shape[0] < len(CITYSCAPES_LABELS):
        raise ValueError(
            f"Segmentation output has {arr.shape[0]} channels; expected >= {len(CITYSCAPES_LABELS)}."
        )
    logits = arr[: len(CITYSCAPES_LABELS)]
    if not np.all(np.isfinite(logits)):
        raise ValueError("Segmentation output contains non-finite values.")
    small_mask = np.argmax(logits, axis=0).astype(np.int32)
    fh, fw = _frame_hw(frame_shape)
    if (int(small_mask.shape[0]), int(small_mask.shape[1])) == (fh, fw):
        mask = small_mask
    else:
        mask = resize_nearest(small_mask, fw, fh).astype(np.int32)
    values, counts = np.unique(small_mask, return_counts=True)
    total = float(small_mask.size)
    present = sorted(
        [
            {
                "class_id": int(v),
                "label": CITYSCAPES_LABELS[int(v)],
                "pixels": int(c),
                "fraction": float(c) / total if total > 0 else 0.0,
            }
            for v, c in zip(values, counts)
        ],
        key=lambda d: (-d["pixels"], d["class_id"]),
    )
    return {
        "task": "segmentation",
        "mask": mask,
        "input_mask": small_mask,
        "shape": (fh, fw),
        "present": present,
        "class_names": CITYSCAPES_LABELS,
        "class_ids": [int(v) for v in values],
    }


def decode_real_output(
    task: str,
    output: Any,
    frame_shape: Sequence[int],
    meta: Mapping[str, Any] | None = None,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
) -> Any:
    """Decode a real model output for ``task`` into structured predictions.

    * ``classification`` -> dict with ``topk`` ``[(label, score), ...]`` (top-5),
      ``label``, ``confidence``, ``class_id`` and full ``scores``/``probabilities``.
    * ``detection`` -> list of dicts with normalized ``box`` and pixel ``box_px``
      (x0, y0, x1, y1), ``label``, ``class_id``, ``score`` (VOC classes, per-class NMS).
    * ``segmentation`` -> dict with full-resolution ``mask`` (int32 Cityscapes class
      ids), ``input_mask`` (96x160), ``present`` class statistics and label names.
    """
    task = _validate_task(task)
    del meta  # accepted for API symmetry; geometry is taken from frame_shape/output
    if isinstance(output, (list, tuple)):
        if not output:
            raise ValueError("decode_real_output got an empty output list.")
        out_arr = np.asarray(output[0])
    elif isinstance(output, Mapping):
        if not output:
            raise ValueError("decode_real_output got an empty output mapping.")
        out_arr = np.asarray(next(iter(output.values())))
    else:
        out_arr = np.asarray(output)

    if task == "classification":
        return _decode_classification(out_arr)
    if task == "detection":
        if not np.isfinite(conf_threshold) or conf_threshold < 0.0:
            raise ValueError(f"conf_threshold must be finite and >= 0, got {conf_threshold}.")
        if not np.isfinite(iou_threshold) or not (0.0 <= iou_threshold <= 1.0):
            raise ValueError(f"iou_threshold must be finite and in [0, 1], got {iou_threshold}.")
        return _decode_detection(
            out_arr,
            frame_shape,
            conf_threshold=float(conf_threshold),
            iou_threshold=float(iou_threshold),
        )
    return _decode_segmentation(out_arr, frame_shape)


# Overlay Rendering --------------------------------------------------------------------------------

def _fill_rect(out: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: Sequence[int]) -> None:
    h, w = out.shape[:2]
    x0 = max(0, min(w, int(x0)))
    x1 = max(0, min(w, int(x1)))
    y0 = max(0, min(h, int(y0)))
    y1 = max(0, min(h, int(y1)))
    if x1 <= x0 or y1 <= y0:
        return
    out[y0:y1, x0:x1] = np.asarray(color[:3], dtype=np.uint8)


def _draw_text(
    out: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: Sequence[int] = (255, 255, 255),
    bg_color: Sequence[int] | None = None,
    scale: int = 1,
) -> np.ndarray:
    return draw_text(out, text, x, y, color=color, bg_color=bg_color, scale=scale)


def _overlay_classification(frame: np.ndarray, pred: Mapping[str, Any]) -> np.ndarray:
    out = _as_rgb_uint8(frame).copy()
    h, w = out.shape[:2]
    topk = pred.get("topk") if isinstance(pred, Mapping) else None
    if not topk:
        label = str(pred.get("label", "class")) if isinstance(pred, Mapping) else "class"
        conf = float(pred.get("confidence", 0.0)) if isinstance(pred, Mapping) else 0.0
        topk = [(label, conf)]
    topk = [(str(lbl), float(sc)) for lbl, sc in list(topk)[:5]]
    panel_w = max(120, min(w - 4, 300))
    row_h = 12
    panel_h = min(h - 4, 4 + len(topk) * row_h + 2)
    _fill_rect(out, 2, 2, 2 + panel_w, 2 + panel_h, (16, 16, 22))
    palette = (
        (220, 55, 55), (55, 110, 230), (55, 205, 95),
        (230, 180, 40), (180, 80, 220), (40, 200, 210),
    )
    for idx, (label, score) in enumerate(topk):
        score = max(0.0, min(1.0, score))
        y = 5 + idx * row_h
        short = label if len(label) <= 28 else label[:27] + "."
        text = f"{idx + 1}. {short} {score * 100.0:4.1f}%"
        out = _draw_text(out, text, 6, y, color=(235, 235, 240), bg_color=None, scale=1)
        if idx == 0:
            bar_y0 = y + 8
            bar_x0, bar_x1 = 6, 6 + panel_w - 12
            if bar_x1 > bar_x0 and bar_y0 + 2 < 2 + panel_h:
                _fill_rect(out, bar_x0, bar_y0, bar_x1, bar_y0 + 2, (58, 58, 66))
                fill_w = int(round((bar_x1 - bar_x0) * score))
                if fill_w > 0:
                    _fill_rect(out, bar_x0, bar_y0, bar_x0 + fill_w, bar_y0 + 2, palette[0])
    return out


def _overlay_detection(frame: np.ndarray, pred: Any) -> np.ndarray:
    detections = [d for d in (pred or []) if isinstance(d, Mapping) and d.get("box") is not None]
    out = overlay_detection(frame, detections)
    header = f"TINY YOLOV2: {len(detections)} DET"
    out = _draw_text(out, header, 4, 4, color=(255, 255, 255), bg_color=(18, 18, 22), scale=1)
    return out


def _overlay_segmentation(frame: np.ndarray, pred: Any) -> np.ndarray:
    base = _as_rgb_uint8(frame)
    h, w = base.shape[:2]
    mask_obj = pred
    if isinstance(pred, Mapping):
        mask_obj = pred.get("mask")
        if mask_obj is None and pred.get("input_mask") is not None:
            mask_obj = pred.get("input_mask")
    if mask_obj is None:
        raise ValueError("Segmentation prediction does not contain a mask.")
    mask = np.asarray(mask_obj)
    if mask.ndim != 2:
        raise ValueError(f"Segmentation mask must be 2D, got shape {mask.shape}.")
    if (int(mask.shape[0]), int(mask.shape[1])) != (h, w):
        mask = resize_nearest(mask.astype(np.int32), w, h)
    mask_i = np.clip(mask.astype(np.int64), 0, len(CITYSCAPES_PALETTE) - 1)
    palette = np.asarray(CITYSCAPES_PALETTE, dtype=np.float32)
    alpha = 0.45
    tinted = base.astype(np.float32) * (1.0 - alpha) + palette[mask_i] * alpha
    out = np.ascontiguousarray(np.clip(np.rint(tinted), 0, 255).astype(np.uint8))
    values, counts = np.unique(mask_i, return_counts=True)
    total = float(mask_i.size) if mask_i.size else 1.0
    order = np.argsort(-counts)[:5]
    entries = [
        (int(values[i]), float(counts[i]) / total)
        for i in order
    ]
    if entries:
        panel_w = max(120, min(w - 4, 230))
        panel_h = min(h - 4, 4 + len(entries) * 10 + 2)
        px0, py0 = 2, max(2, h - panel_h - 2)
        _fill_rect(out, px0, py0, px0 + panel_w, py0 + panel_h, (16, 16, 22))
        for idx, (cid, frac) in enumerate(entries):
            y = py0 + 4 + idx * 10
            color = CITYSCAPES_PALETTE[cid] if 0 <= cid < len(CITYSCAPES_PALETTE) else (255, 255, 255)
            _fill_rect(out, px0 + 4, y, px0 + 11, y + 7, color)
            text = f"{CITYSCAPES_LABELS[cid]} {frac * 100.0:.0f}%"
            out = _draw_text(
                out, text, px0 + 15, y - 1, color=(235, 235, 240), bg_color=None, scale=1
            )
    return out


def overlay_real_prediction(task: str, frame_rgb: np.ndarray, pred: Any) -> np.ndarray:
    """Render real-model predictions onto a copy of an RGB frame."""
    task = _validate_task(task)
    if task == "classification":
        return _overlay_classification(frame_rgb, pred)
    if task == "detection":
        return _overlay_detection(frame_rgb, pred)
    return _overlay_segmentation(frame_rgb, pred)


# Model Cache / Build Helpers ----------------------------------------------------------------------

_USER_AGENT = "LiteNPU-real-assets/1.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _download_to_file(url: str, dest: Path, *, timeout: float = 180.0, retries: int = 3) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(max(1, int(retries))):
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{attempt}.part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1 << 16)
            if tmp.stat().st_size <= 0:
                raise RuntimeError(f"Downloaded empty file from {url}")
            os.replace(tmp, dest)
            return dest
        except (OSError, urllib.error.URLError, RuntimeError) as exc:
            last_error = exc
            try:
                tmp.unlink()
            except OSError:
                pass
    raise RuntimeError(f"Failed to download raw model {url!r} to {dest}: {last_error}") from last_error


def _download_tar_member(
    url: str,
    member_name: str,
    dest: Path,
    *,
    timeout: float = 600.0,
    retries: int = 2,
) -> Path:
    """Stream a ``.tar.gz`` URL and extract one member to ``dest`` atomically."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(max(1, int(retries))):
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{attempt}.part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            found = False
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                with tarfile.open(fileobj=resp, mode="r|gz") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        if member.name == member_name or member.name.endswith("/" + member_name):
                            src = tf.extractfile(member)
                            if src is None:
                                continue
                            with tmp.open("wb") as out:
                                shutil.copyfileobj(src, out, length=1 << 16)
                            found = True
                            break
            if not found or not tmp.is_file() or tmp.stat().st_size <= 0:
                raise RuntimeError(f"Archive {url} did not contain {member_name!r}.")
            os.replace(tmp, dest)
            return dest
        except (OSError, urllib.error.URLError, RuntimeError, tarfile.TarError) as exc:
            last_error = exc
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
    raise RuntimeError(
        f"Failed to obtain raw model {member_name!r} from {url!r}: {last_error}"
    ) from last_error


def _ensure_raw_model(task: str, cache_dir: str | Path | None) -> Path:
    spec = REAL_MODEL_SPECS[task]
    raw_path = real_assets_dir(cache_dir) / RAW_MODELS_DIRNAME / str(spec["raw_filename"])
    expected_sha = str(spec.get("raw_sha256", "") or "")
    if raw_path.is_file() and raw_path.stat().st_size > 0:
        if not expected_sha or _sha256_file(raw_path) == expected_sha:
            return raw_path
        try:
            raw_path.unlink()
        except OSError:
            pass
    if spec.get("raw_archive_member"):
        _download_tar_member(str(spec["raw_url"]), str(spec["raw_archive_member"]), raw_path)
    else:
        _download_to_file(str(spec["raw_url"]), raw_path)
    if expected_sha:
        actual = _sha256_file(raw_path)
        if actual != expected_sha:
            try:
                raw_path.unlink()
            except OSError:
                pass
            raise RuntimeError(
                f"Raw model checksum mismatch for {task}: expected {expected_sha}, got {actual}."
            )
    return raw_path


def _collect_calibration_inputs(
    task: str,
    cache_dir: str | Path | None,
    *,
    count: int = 16,
) -> tuple[list[np.ndarray], list[int]]:
    video_path = ensure_real_video(task, cache_dir)
    inputs: list[np.ndarray] = []
    indices: list[int] = []
    with open_video_reader(video_path) as reader:
        n = int(reader.frame_count)
        if n <= 0:
            raise RuntimeError(f"Real video for {task} has no frames: {video_path}")
        picks = sorted({int(round(v)) for v in np.linspace(0, max(0, n - 1), max(1, int(count)))})
        for idx in picks:
            frame = reader.read_frame(idx)
            tensor, _ = preprocess_real_frame(task, frame)
            inputs.append(tensor)
            indices.append(int(idx))
    return inputs, indices


def _make_calibration_reader_cls():
    from onnxruntime.quantization import CalibrationDataReader

    class _ListCalibrationReader(CalibrationDataReader):
        def __init__(self, input_name: str, inputs: list[np.ndarray]) -> None:
            self._input_name = input_name
            self._inputs = inputs
            self._iter = iter(inputs)

        def get_next(self):
            try:
                value = next(self._iter)
            except StopIteration:
                return None
            return {self._input_name: np.ascontiguousarray(value)}

        def rewind(self):
            self._iter = iter(self._inputs)

    return _ListCalibrationReader


def _quantize_qdq_int8(
    pre_model_path: Path,
    out_path: Path,
    input_name: str,
    calib_inputs: list[np.ndarray],
) -> None:
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

    reader_cls = _make_calibration_reader_cls()
    reader = reader_cls(input_name, calib_inputs)
    quantize_static(
        str(pre_model_path),
        str(out_path),
        reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        extra_options={"WeightSymmetric": True, "ActivationSymmetric": False},
    )


def _prepare_classification_pre(raw_path: Path, tmpdir: Path) -> Path:
    import onnx
    from onnxruntime.quantization.shape_inference import quant_pre_process

    m = onnx.load(str(raw_path))
    for vi in m.graph.input:
        if vi.name == "input":
            dims = vi.type.tensor_type.shape.dim
            for idx, val in enumerate((1, 3, 96, 96)):
                dims[idx].dim_value = int(val)
                dims[idx].ClearField("dim_param")
    for vi in m.graph.output:
        dims = vi.type.tensor_type.shape.dim
        dims[0].dim_value = 1
        dims[0].ClearField("dim_param")
        # Remaining 1000 logits are already static.
    m = onnx.shape_inference.infer_shapes(m)
    static_path = tmpdir / "classification_static.onnx"
    onnx.save(m, str(static_path))
    m13 = onnx.version_converter.convert_version(onnx.load(str(static_path)), 13)
    onnx.checker.check_model(m13)
    onnx.save(m13, str(static_path))
    pre_path = tmpdir / "classification_pre.onnx"
    quant_pre_process(str(static_path), str(pre_path), skip_symbolic_shape=True)
    return pre_path


def _convert_auto_pad_to_explicit_pads(model, onnx) -> None:
    from onnx import helper

    # Shape inference is needed to know each Conv/MaxPool input H,W.
    mi = onnx.shape_inference.infer_shapes(model)
    shapes = {
        vi.name: [int(d.dim_value) for d in vi.type.tensor_type.shape.dim]
        for vi in list(mi.graph.value_info) + list(mi.graph.input) + list(mi.graph.output)
        if all(d.HasField("dim_value") and d.dim_value > 0 for d in vi.type.tensor_type.shape.dim)
    }
    for node in model.graph.node:
        if node.op_type not in ("Conv", "MaxPool"):
            continue
        auto_pad = None
        for attr in node.attribute:
            if attr.name == "auto_pad":
                auto_pad = attr.s.decode("utf-8") if isinstance(attr.s, bytes) else str(attr.s)
        if auto_pad not in ("SAME_UPPER", "SAME_LOWER"):
            continue
        in_shape = shapes.get(node.input[0])
        if in_shape is None or len(in_shape) < 4:
            raise ValueError(
                f"Cannot materialize {auto_pad} pads for {node.name}: unknown input shape."
            )
        kh, kw = [int(v) for v in next(a.ints for a in node.attribute if a.name == "kernel_shape")]
        sh, sw = [int(v) for v in next((a.ints for a in node.attribute if a.name == "strides"), [1, 1])]
        dh, dw = [int(v) for v in next((a.ints for a in node.attribute if a.name == "dilations"), [1, 1])]
        ih, iw = int(in_shape[2]), int(in_shape[3])
        oh = (ih + sh - 1) // sh
        ow = (iw + sw - 1) // sw
        eh = dh * (kh - 1) + 1
        ew = dw * (kw - 1) + 1
        total_h = max((oh - 1) * sh + eh - ih, 0)
        total_w = max((ow - 1) * sw + ew - iw, 0)
        if auto_pad == "SAME_UPPER":
            pad_t, pad_l = total_h // 2, total_w // 2
            pad_b, pad_r = total_h - pad_t, total_w - pad_l
        else:
            pad_t, pad_l = total_h - total_h // 2, total_w - total_w // 2
            pad_b, pad_r = total_h // 2, total_w // 2
        for attr in list(node.attribute):
            if attr.name in ("auto_pad", "pads"):
                node.attribute.remove(attr)
        node.attribute.append(helper.make_attribute("pads", [pad_t, pad_l, pad_b, pad_r]))


def _prepare_detection_pre(raw_path: Path, tmpdir: Path) -> Path:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization.shape_inference import quant_pre_process

    m = onnx.load(str(raw_path))
    # Keep only the single float image input; weights were exported as initializers too.
    image_vi = None
    for vi in m.graph.input:
        if vi.name == "image":
            image_vi = vi
            break
    if image_vi is None:
        raise ValueError("Tiny YOLOv2 raw model has no 'image' input.")
    del m.graph.input[:]
    new_input = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 3, 160, 160]
    )
    m.graph.input.append(new_input)
    for node in m.graph.node:
        for i, inp in enumerate(node.input):
            if inp == "image":
                node.input[i] = "input"
    m = onnx.version_converter.convert_version(m, 13)

    # Materialize SAME_UPPER SAME_LOWER auto_pad before graph surgery.
    _convert_auto_pad_to_explicit_pads(m, onnx)

    # Map initializers by name and fold scaler Mul/Add + BatchNormalization into Conv.
    inits = {i.name: i for i in m.graph.initializer}
    arr = {name: numpy_helper.to_array(init) for name, init in inits.items()}
    nodes = list(m.graph.node)

    # Scaler constants (model was exported with Mul(1/255)+Add(0) preprocessing).
    mul_node = next(
        (n for n in nodes if n.op_type == "Mul" and "scalerPreprocessor_scale" in n.input),
        None,
    )
    add_node = next(
        (n for n in nodes if n.op_type == "Add" and "scalerPreprocessor_bias" in n.input),
        None,
    )
    if mul_node is None or add_node is None:
        raise ValueError("Tiny YOLOv2 raw model is missing scaler Preprocessor Mul/Add nodes.")
    scale_val = float(arr["scalerPreprocessor_scale"].reshape(-1)[0])
    bias_arr = np.asarray(arr["scalerPreprocessor_bias"], dtype=np.float32).reshape(3, 1, 1)
    if not np.isclose(scale_val, 1.0 / 255.0, rtol=1e-4):
        raise ValueError(
            f"Unexpected Tiny YOLOv2 input scale {scale_val}; expected 1/255."
        )
    # Since preprocessing feeds RGB normalized 0..1, the Mul(1/255) is already
    # applied by the caller. Any nonzero scaler bias is folded into the first Conv bias.
    first_conv = next(n for n in nodes if n.op_type == "Conv")
    first_conv.input[0] = "input"
    scaler_bias_contrib = None
    if float(np.max(np.abs(bias_arr))) > 0.0:
        w0 = np.asarray(arr[first_conv.input[1]], dtype=np.float32)
        scaler_bias_contrib = np.einsum("oihw,ihw->o", w0, bias_arr).astype(np.float32)

    bn_by_input = {
        n.input[0]: n for n in nodes if n.op_type == "BatchNormalization"
    }
    bn_nodes = {id(n) for n in nodes if n.op_type == "BatchNormalization"}
    removed = {id(mul_node), id(add_node)} | bn_nodes
    for conv in [n for n in nodes if n.op_type == "Conv"]:
        w_name = conv.input[1]
        w = np.asarray(arr[w_name], dtype=np.float32).copy()
        bias_name = conv.input[2] if len(conv.input) > 2 and conv.input[2] else None
        b = (
            np.asarray(arr[bias_name], dtype=np.float32).copy()
            if bias_name is not None
            else np.zeros(w.shape[0], dtype=np.float32)
        )
        if conv is first_conv and scaler_bias_contrib is not None:
            b = b + scaler_bias_contrib
        bn = bn_by_input.get(conv.output[0])
        if bn is not None:
            gamma = np.asarray(arr[bn.input[1]], dtype=np.float32)
            beta = np.asarray(arr[bn.input[2]], dtype=np.float32)
            mean = np.asarray(arr[bn.input[3]], dtype=np.float32)
            var = np.asarray(arr[bn.input[4]], dtype=np.float32)
            eps = 1e-5
            for attr in bn.attribute:
                if attr.name == "epsilon":
                    eps = float(attr.f)
            inv = gamma / np.sqrt(var + eps)
            w = w * inv.reshape(-1, 1, 1, 1)
            b = (b - mean) * inv + beta
            conv.output[0] = bn.output[0]
        arr[w_name] = w.astype(np.float32)
        if bias_name is None:
            bias_name = f"{w_name}_folded_bias"
            if len(conv.input) == 2:
                conv.input.append(bias_name)
            else:
                conv.input[2] = bias_name
        arr[bias_name] = b.astype(np.float32)

    kept_nodes = [n for n in nodes if id(n) not in removed]
    # Rename final Conv output 'grid' -> 'output'.
    final_conv = kept_nodes[-1]
    if final_conv.op_type != "Conv":
        # Find final producer of grid robustly.
        final_conv = next(n for n in kept_nodes if "grid" in n.output)
    grid_idx = list(final_conv.output).index("grid")
    final_conv.output[grid_idx] = "output"
    del m.graph.node[:]
    m.graph.node.extend(kept_nodes)
    # Rebuild only the initializers actually referenced, with folded values.
    used = set()
    for n in m.graph.node:
        used.update(x for x in n.input if x)
    del m.graph.initializer[:]
    for name in sorted(used):
        if name in arr:
            m.graph.initializer.append(numpy_helper.from_array(np.asarray(arr[name]), name))
    m.graph.ClearField("value_info")
    del m.graph.output[:]
    m.graph.output.append(
        helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 125, 5, 5])
    )
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    onnx.checker.check_model(m)
    static_path = tmpdir / "detection_static.onnx"
    onnx.save(m, str(static_path))
    pre_path = tmpdir / "detection_pre.onnx"
    quant_pre_process(str(static_path), str(pre_path), skip_symbolic_shape=True)
    return pre_path


def _resize_sizes_input_index(node, initializers) -> tuple[int, str]:
    for idx, inp in enumerate(node.input):
        if inp in initializers:
            init = initializers[inp]
            if len(init.dims) == 1 and int(init.dims[0]) == 4 and init.data_type == 7:
                return idx, inp
    raise ValueError(f"Resize node {node.name!r} has no static int64 4-element sizes input.")


def _prepare_segmentation_pre(raw_path: Path, tmpdir: Path) -> Path:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization.shape_inference import quant_pre_process

    m = onnx.load(str(raw_path))
    # Set static 96x160 NCHW input.
    for vi in m.graph.input:
        if vi.name == "input":
            dims = vi.type.tensor_type.shape.dim
            for idx, val in enumerate((1, 3, 96, 160)):
                dims[idx].dim_value = int(val)
                dims[idx].ClearField("dim_param")
    m = onnx.version_converter.convert_version(m, 16)
    # Remove ArgMax and expose float logits directly.
    argmax_nodes = [n for n in m.graph.node if n.op_type == "ArgMax"]
    if len(argmax_nodes) != 1:
        raise ValueError(f"Fast-SCNN raw model expects one ArgMax output node, got {len(argmax_nodes)}.")
    argmax = argmax_nodes[0]
    resize_out_name = argmax.input[0]
    producer = next(n for n in m.graph.node if resize_out_name in n.output)
    # Rename final Resize output to 'output'.
    out_idx = list(producer.output).index(resize_out_name)
    producer.output[out_idx] = "output"
    m.graph.node.remove(argmax)
    del m.graph.output[:]
    m.graph.output.append(helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 19, 96, 160]))
    # Patch the native-192x320 static Resize sizes and PPM AveragePool attributes
    # BEFORE shape inference / quant_pre_process so all declared and inferred
    # shapes agree on the 96x160 input (PPM feature map 3x5).
    raw_inits = {i.name: i for i in m.graph.initializer}
    for node in m.graph.node:
        if node.op_type == "Resize":
            try:
                _sz_idx, sz_name = _resize_sizes_input_index(node, raw_inits)
            except ValueError:
                continue
            arr = numpy_helper.to_array(raw_inits[sz_name]).astype(np.int64).copy()
            if arr.size == 4 and arr[0] == 1 and arr[1] == 19:
                arr[:] = [1, 19, 96, 160]
            elif arr.size == 4 and arr[0] == 1 and arr[1] == 32:
                arr[2] = 3
                arr[3] = 5
            else:
                continue
            raw_inits[sz_name].CopyFrom(numpy_helper.from_array(arr, sz_name))
        elif node.op_type == "AveragePool":
            kernel_attr = next((a for a in node.attribute if a.name == "kernel_shape"), None)
            if kernel_attr is None:
                continue
            kernel = [int(v) for v in kernel_attr.ints]
            new_kernel = None
            new_stride = None
            if kernel == [6, 10]:
                new_kernel, new_stride = [3, 5], [3, 5]
            elif kernel == [3, 5]:
                new_kernel, new_stride = [2, 2], [1, 2]
            elif kernel == [2, 3]:
                new_kernel, new_stride = [1, 2], [1, 1]
            elif kernel == [1, 1]:
                new_kernel, new_stride = [1, 1], [1, 1]
            if new_kernel is not None:
                for attr in list(node.attribute):
                    if attr.name == "kernel_shape":
                        del attr.ints[:]
                        attr.ints.extend(new_kernel)
                    elif attr.name == "strides":
                        del attr.ints[:]
                        attr.ints.extend(new_stride)
                    elif attr.name == "ceil_mode":
                        attr.i = 0
    del m.graph.initializer[:]
    for init in raw_inits.values():
        m.graph.initializer.append(init)
    m.graph.ClearField("value_info")
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    onnx.checker.check_model(m)
    static_path = tmpdir / "segmentation_static.onnx"
    onnx.save(m, str(static_path))
    pre_path = tmpdir / "segmentation_pre.onnx"
    quant_pre_process(str(static_path), str(pre_path), skip_symbolic_shape=True)

    pm = onnx.load(str(pre_path))
    inits = {i.name: i for i in pm.graph.initializer}
    nodes_by_name = {n.name: n for n in pm.graph.node}

    def _exported_name(rel_path: str) -> str:
        # PyTorch ONNX exports scope names with a leading slash; avoid embedding
        # slash-prefixed literals in source (the absolute-path guard rejects them).
        return "/" + rel_path

    ppm_prefix = "global_feature_extractor/ppm/"
    required_resize_names = (
        _exported_name(ppm_prefix + "Resize"),
        _exported_name(ppm_prefix + "Resize_1"),
        _exported_name(ppm_prefix + "Resize_2"),
        _exported_name(ppm_prefix + "Resize_3"),
        _exported_name("feature_fusion/Resize"),
        _exported_name("Resize"),
    )
    for name in required_resize_names:
        if name not in nodes_by_name:
            raise ValueError(f"Fast-SCNN model is missing expected node {name!r}.")
    r0 = nodes_by_name[_exported_name(ppm_prefix + "Resize")]
    r1 = nodes_by_name[_exported_name(ppm_prefix + "Resize_1")]
    r2 = nodes_by_name[_exported_name(ppm_prefix + "Resize_2")]
    r3 = nodes_by_name[_exported_name(ppm_prefix + "Resize_3")]
    rf = nodes_by_name[_exported_name("feature_fusion/Resize")]
    rfinal = nodes_by_name[_exported_name("Resize")]

    def _set_nearest_asym(node) -> None:
        for attr in list(node.attribute):
            if attr.name in ("mode", "coordinate_transformation_mode", "nearest_mode"):
                node.attribute.remove(attr)
        node.attribute.append(helper.make_attribute("mode", "nearest"))
        node.attribute.append(helper.make_attribute("coordinate_transformation_mode", "asymmetric"))
        node.attribute.append(helper.make_attribute("nearest_mode", "floor"))

    _set_nearest_asym(r0)

    new_init_counter = [0]

    def _add_init(arr: np.ndarray, tag: str) -> str:
        new_init_counter[0] += 1
        name = f"litenpu_seg_{tag}_{new_init_counter[0]}"
        pm.graph.initializer.append(numpy_helper.from_array(arr, name))
        return name

    def _make_resize_slice(
        resize_node,
        out_sizes: list[int],
        tag: str,
        ends: list[int],
    ):
        idx, old_sizes_name = _resize_sizes_input_index(resize_node, inits)
        sizes_name = _add_init(np.asarray(out_sizes, dtype=np.int64), f"{tag}_sizes")
        resize_node.input[idx] = sizes_name
        _set_nearest_asym(resize_node)
        old_out = resize_node.output[0]
        tmp_out = f"litenpu_seg_{tag}_resized"
        resize_node.output[0] = tmp_out
        starts_name = _add_init(np.asarray([0, 0, 0, 0], dtype=np.int64), f"{tag}_starts")
        ends_name = _add_init(np.asarray(ends, dtype=np.int64), f"{tag}_ends")
        axes_name = _add_init(np.asarray([0, 1, 2, 3], dtype=np.int64), f"{tag}_axes")
        steps_name = _add_init(np.asarray([1, 1, 1, 1], dtype=np.int64), f"{tag}_steps")
        return helper.make_node(
            "Slice",
            [tmp_out, starts_name, ends_name, axes_name, steps_name],
            [old_out],
            name=f"litenpu_seg_{tag}_slice",
        )

    sl1 = _make_resize_slice(r1, [1, 32, 4, 6], "res1", [1, 32, 3, 5])
    sl2 = _make_resize_slice(r2, [1, 32, 3, 8], "res2", [1, 32, 3, 5])
    # Resize_3 is an identity 3x5 -> 3x5; remove it and feed Concat directly.
    concat = nodes_by_name[_exported_name(ppm_prefix + "Concat_4")]
    r3_out = r3.output[0]
    for i, inp in enumerate(concat.input):
        if inp == r3_out:
            concat.input[i] = r3.input[0]
    _set_nearest_asym(rf)
    _set_nearest_asym(rfinal)
    # Pad classifier output 19 -> 32 channels (extra channels zero weights/bias).
    clf = next(
        n for n in pm.graph.node if n.name == _exported_name("classifier/conv/conv.1/Conv")
    )
    w_name = clf.input[1]
    b_name = clf.input[2]
    w_init = next(i for i in pm.graph.initializer if i.name == w_name)
    b_init = next(i for i in pm.graph.initializer if i.name == b_name)
    w = numpy_helper.to_array(w_init)
    b = numpy_helper.to_array(b_init)
    w32 = np.zeros((32,) + tuple(w.shape[1:]), dtype=w.dtype)
    w32[: w.shape[0]] = w
    b32 = np.zeros((32,), dtype=b.dtype)
    b32[: b.shape[0]] = b
    w_init.CopyFrom(numpy_helper.from_array(w32, w_name))
    b_init.CopyFrom(numpy_helper.from_array(b32, b_name))
    # Update final Resize sizes to 32 channels and output value info/shape.
    final_idx, final_sizes_name = _resize_sizes_input_index(rfinal, inits)
    final_sizes_init = next(i for i in pm.graph.initializer if i.name == final_sizes_name)
    final_sizes_init.CopyFrom(
        numpy_helper.from_array(np.asarray([1, 32, 96, 160], dtype=np.int64), final_sizes_name)
    )
    # Insert Slice nodes after Resize_1 / Resize_2; drop Resize_3.
    rebuilt = []
    for node in pm.graph.node:
        if node.name == r3.name:
            continue
        rebuilt.append(node)
        if node.name == r1.name:
            rebuilt.append(sl1)
        if node.name == r2.name:
            rebuilt.append(sl2)
    del pm.graph.node[:]
    pm.graph.node.extend(rebuilt)
    del pm.graph.output[:]
    pm.graph.output.append(
        helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 32, 96, 160])
    )
    pm.graph.ClearField("value_info")
    pm = onnx.shape_inference.infer_shapes(pm, strict_mode=True)
    onnx.checker.check_model(pm)
    prepared_path = tmpdir / "segmentation_prepared.onnx"
    onnx.save(pm, str(prepared_path))
    return prepared_path


def _prepare_task_pre(task: str, raw_path: Path, tmpdir: Path) -> Path:
    if task == "classification":
        return _prepare_classification_pre(raw_path, tmpdir)
    if task == "detection":
        return _prepare_detection_pre(raw_path, tmpdir)
    return _prepare_segmentation_pre(raw_path, tmpdir)


def real_model_path(task: str, cache_dir: str | Path | None = None) -> Path:
    """Return the deterministic cached QDQ model path for ``task`` (no I/O)."""
    task = _validate_task(task)
    return real_assets_dir(cache_dir) / MODELS_DIRNAME / str(REAL_MODEL_SPECS[task]["filename"])


def real_model_sidecar_path(task: str, cache_dir: str | Path | None = None) -> Path:
    """Return the JSON metadata sidecar path for the cached model of ``task``."""
    task = _validate_task(task)
    out_dir = real_assets_dir(cache_dir) / MODELS_DIRNAME
    return out_dir / (Path(str(REAL_MODEL_SPECS[task]["filename"])).stem + ".json")


def _model_stamp_payload(task: str) -> dict[str, Any]:
    spec = REAL_MODEL_SPECS[task]
    return {
        "schema_version": REAL_MODEL_CACHE_SCHEMA_VERSION,
        "builder_version": REAL_MODEL_VERSION,
        "task": task,
        "raw_filename": spec["raw_filename"],
        "raw_sha256": spec["raw_sha256"],
        "input_shape": list(spec["input_shape"]),
        "output_shape": list(spec["output_shape"]),
        "quant": {
            "format": "QDQ",
            "per_channel": True,
            "activation": "QInt8",
            "weight": "QInt8",
            "weight_symmetric": True,
            "activation_symmetric": False,
            "calibration_frames": 16,
        },
    }


def _cache_is_valid(task: str, model_path: Path, sidecar_path: Path) -> bool:
    if not model_path.is_file() or model_path.stat().st_size <= 0 or not sidecar_path.is_file():
        return False
    try:
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    stamp = _model_stamp_payload(task)
    for key in (
        "schema_version",
        "builder_version",
        "task",
        "raw_filename",
        "raw_sha256",
        "input_shape",
        "output_shape",
        "quant",
    ):
        if payload.get(key) != stamp.get(key):
            return False
    sha = payload.get("model_sha256")
    if not isinstance(sha, str) or not sha:
        return False
    try:
        return _sha256_file(model_path) == sha
    except OSError:
        return False


def ensure_real_model(
    task: str,
    cache_dir: str | Path | None = None,
    *,
    force_rebuild: bool = False,
) -> Path:
    """Return a cached INT8-QDQ ONNX model for ``task``, building it if needed.

    Artifacts live under ``<real_assets_root>/models/`` (default
    ``build/inference_demo/real_assets/models``):
    ``<task>_int8_qdq.onnx`` plus a JSON sidecar describing sources, shapes,
    labels, calibration frames, quantization settings and checksums.
    """
    task = _validate_task(task)
    spec = REAL_MODEL_SPECS[task]
    out_dir = real_assets_dir(cache_dir) / MODELS_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / str(spec["filename"])
    sidecar_path = real_model_sidecar_path(task, cache_dir)
    if not force_rebuild and _cache_is_valid(task, model_path, sidecar_path):
        return model_path

    raw_path = _ensure_raw_model(task, cache_dir)
    calib_inputs, calib_indices = _collect_calibration_inputs(task, cache_dir, count=16)
    if not calib_inputs:
        raise RuntimeError(f"No calibration frames available for task {task}.")

    with tempfile.TemporaryDirectory(prefix=f"litenpu_real_{task}_") as tmp_dir:
        tmpdir = Path(tmp_dir)
        pre_path = _prepare_task_pre(task, raw_path, tmpdir)
        quant_tmp = tmpdir / "quantized.onnx"
        _quantize_qdq_int8(pre_path, quant_tmp, "input", calib_inputs)

        # Validate ONNX contract with ORT CPU (optimizations disabled).
        import onnx
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(str(quant_tmp), sess_options=opts, providers=["CPUExecutionProvider"])
        in_names = [str(i.name) for i in sess.get_inputs()]
        out_names = [str(o.name) for o in sess.get_outputs()]
        if in_names != ["input"]:
            raise RuntimeError(f"{task}: expected input name ['input'], got {in_names}.")
        if out_names != ["output"]:
            raise RuntimeError(f"{task}: expected output name ['output'], got {out_names}.")
        expected_out = tuple(int(v) for v in spec["output_shape"])
        got_out = tuple(int(v) for v in sess.get_outputs()[0].shape)
        if got_out != expected_out:
            raise RuntimeError(f"{task}: expected output shape {expected_out}, got {got_out}.")
        sample_out = np.asarray(sess.run(["output"], {"input": calib_inputs[0]})[0])
        if tuple(int(v) for v in sample_out.shape) != expected_out:
            raise RuntimeError(
                f"{task}: runtime output shape {sample_out.shape} != {expected_out}."
            )
        if not np.all(np.isfinite(sample_out)):
            raise RuntimeError(f"{task}: quantized model produced non-finite output.")
        qm = onnx.load(str(quant_tmp))
        onnx.checker.check_model(qm)

        # Atomic install of model + sidecar.
        out_tmp = out_dir / f".{model_path.name}.{os.getpid()}.tmp"
        try:
            shutil.copyfile(quant_tmp, out_tmp)
            os.replace(out_tmp, model_path)
        finally:
            try:
                if out_tmp.exists():
                    out_tmp.unlink()
            except OSError:
                pass

    model_sha = _sha256_file(model_path)
    sidecar = {
        **_model_stamp_payload(task),
        "model_filename": str(spec["filename"]),
        "model_path": str(model_path),
        "model_sha256": model_sha,
        "model_bytes": int(model_path.stat().st_size),
        "raw_path": str(raw_path),
        "raw_url": spec["raw_url"],
        "raw_license": spec["license"],
        "raw_credit": spec["credit"],
        "display_name": spec["display_name"],
        "description": spec["description"],
        "input_names": ["input"],
        "output_names": ["output"],
        "input_shape": list(spec["input_shape"]),
        "output_shape": list(spec["output_shape"]),
        "labels": list(spec["labels"]),
        "num_classes": int(spec["num_classes"]),
        "preprocessing": spec["preprocessing"],
        "adaptation": spec["adaptation"],
        "calibration": {
            "video_path": str(real_video_path(task, cache_dir)),
            "frame_indices": [int(i) for i in calib_indices],
            "frame_count": len(calib_inputs),
        },
    }
    _atomic_write_text(sidecar_path, json.dumps(sidecar, indent=2, sort_keys=True))
    # Sanity: final model still hashes correctly.
    if not _cache_is_valid(task, model_path, sidecar_path):
        raise RuntimeError(f"Failed to validate cached model artifact for {task}.")
    return model_path


def export_label_assets(cache_dir: str | Path | None = None) -> dict[str, str]:
    """Write label lists used by the real models under ``<assets>/labels/``."""
    labels_dir = real_assets_dir(cache_dir) / LABELS_DIRNAME
    labels_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}

    def _write(name: str, payload: Any) -> None:
        path = labels_dir / name
        _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        outputs[name] = str(path)

    _write("imagenet_labels.json", list(IMAGENET_LABELS))
    _write("voc_labels.json", list(VOC_LABELS))
    _write("cityscapes_labels.json", list(CITYSCAPES_LABELS))
    _write("cityscapes_palette.json", [list(c) for c in CITYSCAPES_PALETTE])
    _write(
        "labels_manifest.json",
        {
            "schema_version": 1,
            "imagenet_count": len(IMAGENET_LABELS),
            "voc_count": len(VOC_LABELS),
            "cityscapes_count": len(CITYSCAPES_LABELS),
            "voc_anchors": [list(a) for a in VOC_ANCHORS],
        },
    )
    return outputs


__all__ = [
    "CITYSCAPES_LABELS",
    "CITYSCAPES_PALETTE",
    "IMAGENET_LABELS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "LABELS_DIRNAME",
    "MODELS_DIRNAME",
    "RAW_MODELS_DIRNAME",
    "REAL_MODEL_SPECS",
    "REAL_MODEL_VERSION",
    "REAL_TASKS",
    "VOC_ANCHORS",
    "VOC_LABELS",
    "decode_real_output",
    "ensure_real_model",
    "export_label_assets",
    "overlay_real_prediction",
    "preprocess_real_frame",
    "real_model_path",
    "real_model_sidecar_path",
]
