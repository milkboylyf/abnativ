"""
 Copyright 2023. Aubin Ramon and Pietro Sormanni. CC BY-NC-SA 4.0
"""
import os
import subprocess

MODELS_GIT_URL = "https://gitlab.developers.cam.ac.uk/ch/sormanni/abnativ-models.git"

# Check what OS we are on
def get_platform():
    return os.uname().sysname

if get_platform() == "Linux" or get_platform() == "Darwin":
    # NOTE: Maybe use /usr/local/share/abnativ/models instead?
    PRETRAINED_MODELS_DIR = os.path.expanduser("~/.abnativ/models/pretrained_models")
elif get_platform() == "Windows":
    PRETRAINED_MODELS_DIR = os.path.expanduser("~\\AppData\\Local\\abnativ\\models\\pretrained_models")
else:
    raise Exception("Unsupported OS")


def clone_models():
    # Clone the models repo
    subprocess.run(["git", "clone", MODELS_GIT_URL, PRETRAINED_MODELS_DIR])

def pull_models():
    # Pull the models repo
    subprocess.run(["git", "pull"], cwd=PRETRAINED_MODELS_DIR)


def init():
    # Create the models directory
    if not os.path.exists(PRETRAINED_MODELS_DIR):
        print("Models not found in %s, downloading..." % PRETRAINED_MODELS_DIR)
        os.makedirs(PRETRAINED_MODELS_DIR)
        # Download the models
        clone_models()
        print("Models downloaded in %s" % PRETRAINED_MODELS_DIR)
    else:
        print("Models found in %s, checking for updates..." % PRETRAINED_MODELS_DIR)
        # Update the models
        pull_models()


#


