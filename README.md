<div align="center">    
 
# AbNatiV: VQ-VAE-based assessment of antibody and nanobody nativeness for engineering, selection, and computational design

</div>

## Reference

> bioRxiv preprint at https://www.biorxiv.org/content/10.1101/2023.04.28.538712v1

## Presentation

AbNatiV is a deep-learning tool for assessing the nativeness of antibodies and nanobodies, 
i.e., their likelihood of belonging to the distribution 
of immune-system derived human antibodies or camelid nanobodies, 
which can be exploited to guide antibody engineering and humanisation.

The model is a vector-quantized variational auto-encoder (VQ-VAE) that generates 
an interpretable nativeness score 
and a residue-level nativeness profile for a given input sequence. 

AbNatiV provides a nativeness score for each of its 4 default training datasets:\
   &emsp; 1. `VH`: human immune-system derived heavy chains,\
   &emsp; 2. `VKappa`: human immune-system derived kappa light chains,\
   &emsp; 3. `VLambda`: human immune-system derived lambda light chains,\
   &emsp; 4. `VHH`: camelid immune-system derived single-domain antibody sequences.

<strong>A web server is available at https://www-cohsoftware.ch.cam.ac.uk/index.php/abnativ</strong>

AbNatiV can additionally be used for humanisation of Fv sequences (paired VH/VL and nanobodies).\
  &emsp; - For nanobodies, it employs a dual-control strategy aiming the increase the humanness of the sequence without decreasing its initial VHH-nativenees,\
  &emsp; - For paired VH/VL, it directly increases the VH-Humanness and VL-Humanneess of both sequences.

Description of the humanisation pipeline is on its way. 

## Setup AbNatiV 

AbNatiV is freely available and can be installed via conda, as follows:

```bash
git clone https://gitlab.developers.cam.ac.uk/ch/sormanni/abnativ.git
cd abnativ
conda env create --name abnativ --file environment.yml
conda activate abnativ
pip install . 
```
NOTE: on Apple Silicon (M1, M2, etc.) you need to install AbNatiV in the following way:
```bash
CONDA_SUBDIR=osx-64
conda create -n abnativ python=3.8
conda activate abnativ
conda config --env --set subdir osx-64
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 -c pytorch
conda env update --file environment.yml
pip install .
```

## AbNatiV command-line interface

### 1 - Antibody nativeness scoring

To score input antibody sequences, use the `abnativ score` command line. You can plot nativeness profiles using the `-plot` option.

AbNatiV provides an interpretable overall nativeness score, which approaches 1 for highly native sequences and where 0.8 represents the threshold that best separates native from non-native sequences. This score is computed for the whole Fv sequence, but can also be computed for individual CDRs or framework region (closest to 1, highest nativeness).

NB: Input antibody sequences need to be aligned to be processed by AbNatiV (AHo scheme). AbNatiV can directly align them with the option `-align`. If working with nanobodies, precise `-isVHH`, it considers the VHH seed for the alignment. `-align` and `-plot` will slow down the scoring. 

<details>
    <summary>See <strong>abnativ score</strong> command line description</summary>

```
abnativ score [-h] [-nat NATIVENESS_TYPE] [-mean] [-i INPUT_FILEPATH_OR_SEQ] [-odir OUTPUT_DIRECTORY] [-oid OUTPUT_ID]
                     [-align] [-isVHH] [-plot]

Use a trained AbNatiV model (default or custom) to score a set of input antibody sequences

optional arguments:
  -h, --help            show this help message and exit
  -nat NATIVENESS_TYPE, --nativeness_type NATIVENESS_TYPE
                        To load the AbNatiV default trained models type VH, VKappa, VLambda, or VHH, otherwise add directly
                        the path to your own AbNatiV trained checkpoint .ckpt (default: VH)
  -mean, --mean_score_only
                        Generate only a file with a score per sequence. If not, generate a second file with a nativeness score
                        per position with a probability score for each aa at each position. (default: False)
  -i INPUT_FILEPATH_OR_SEQ, --input_filepath_or_seq INPUT_FILEPATH_OR_SEQ
                        Filepath to the fasta file .fa to score or directly a single string sequence (default: to_score.fa)
  -odir OUTPUT_DIRECTORY, --output_directory OUTPUT_DIRECTORY
                        Filepath of the folder where all files are saved (default: abnativ_scoring)
  -oid OUTPUT_ID, --output_id OUTPUT_ID
                        Prefix of all the saved filenames (default: antibody_vh)
  -align, --do_align    Do the alignment and the cleaning of the given sequences before scoring. This step can takes a lot of
                        time if the number of sequences is huge. (default: False)
  -isVHH, --is_VHH      Considers the VHH seed for the alignment. It is more suitable when aligning nanobody sequences
                        (default: False)
  -plot, --is_plotting_profiles
                        Plot profile for every input sequence and save them in {output_directory}/{output_id}_profiles.
                        (default: False)
```
</details>


Testing files are presented in `/test`, with examples of output files. 

Examples of `abnativ score` usage:

```bash
# Align and Compute the AbNatiV VH-humanness scores (sequence and residue levels) for a set of sequences in a fasta file
# In directory test/ are saved test_vh_abnativ_seq_scores.csv and test_vh_abnativ_res_scores.csv
# Profile figures are saved in test/test_vh_profiles for each sequence
abnativ score -nat VH -i test/4_heavy_sequences.fa -odir test/test_results2 -oid test_vh -align -plot

# For one single sequence 
abnativ score -nat VH -i EIQLVQSGPELKQPGETVRISCKASGYTFTNYGMNWVKQAPGKGLKWMGWINTYTGEPTYAADFKRRFTFSLETSASTAYLQISNLKNDDTATYFCAKYPHYYGSSHWYFDVWGAGTTVTVSS -odir test/test_results2 -oid test_single_vh -align -plot
```

If you want to use your own trained model for scoring (see bellow `abnativ train`), precise the filepath to the .ckpt checkpoint file with the argument -m instead of the default parameters: VH, VKappa, VLambda or VHH. In that case, the scores won't be linearly rescaled as proposed in the default AbNatiV (see Methods paper). For instance:


```bash
# Align and nativeness scoring from a custom retrained AbNatiV model
abnativ score -nat my_trained_model.ckpt -i test/4_heavy_sequences.fa -odir test -oid test_vh -align
```

Additionally, AbNatiV nativeness scoring can be used directly via its in-built function. For instance: 

```bash
from abnativ.model.scoring_functions import abnativ_scoring

abnativ_scores_df = abnativ_scoring(model_type='VH', fp_fa_or_seq='test/4_heavy_sequences.fa', batch_size=128, 
                                    mean_score_only=False, do_align=True, is_VHH=False, output_dir='test', output_id='test_vh')
```

### 2 - Training AbNatiV

To train AbNativ on a custom input dataset of antibody sequences, use the `abnativ train` command line. 

<details>
    <summary>See <strong>abnativ train</strong> command line description</summary>

```
abnativ train [-h] [-tr TRAIN_FILEPATH] [-va VAL_FILEPATH] [-hp HPARAMS] [-mn MODEL_NAME] [-rn RUN_NAME] [-align]
                     [-isVHH]

Train AbNatiV on a new input dataset of antibody sequences

optional arguments:
  -h, --help            show this help message and exit
  -tr TRAIN_FILEPATH, --train_filepath TRAIN_FILEPATH
                        Filepath to fasta file .fa with sequences for training (default: train_2M.fa)
  -va VAL_FILEPATH, --val_filepath VAL_FILEPATH
                        Filepath to fasta file .fa with sequences for validation (default: val_50k.fa)
  -hp HPARAMS, --hparams HPARAMS
                        Filepath to the hyperparameter dictionary .yml (default: hparams.yml)
  -mn MODEL_NAME, --model_name MODEL_NAME
                        Name of the model to save checkpoints in (default: abnativ_v2)
  -rn RUN_NAME, --run_name RUN_NAME
                        Name of the run to log in Pytorch Lightning (default: abnativ_v2)
  -align, --do_align    Do the alignment and the cleaning of the given sequences before training. This step can takes a lot of
                        time if the number of sequences is huge. (default: False)
  -isVHH, --is_VHH      Considers the VHH seed for the alignment/ It is more suitable when aligning nanobody sequences
                        (default: False)
```

</details>

Example of usage of `abnativ train`: 

```bash
# Train.
abnativ train -tr train_sequences.fa -va val_sequences.fa -hp hparams.yml -mn model_name -rn run_name -align 
```

The hyperparameters need to be provided under a YAML file (see `test/hparams.yml`), such as: 

```bash
embedding_dim_code_book: 64
kernel: 8
learning_rate: 4.0e-05
```

Every epoch of the training will be saved in `./checkpoints/<model_name>` and the logs in `./mlruns`.
The Lightning Pytorch logging can be monitored running `mlflow ui` (see MLflow documentation: https://mlflow.org/docs/1.0.0/tracking.html).

## Contact

Please contact ar2033@cam.ac.uk for any questions or suggestions about the repository.

## Acknowledgements

Part of the training of AbNativV is based on open-source antibody repertoires from the Observed Antibody Space:
> Kovaltsuk, A., Leem, J., Kelm, S., Snowden, J., Deane, C. M., & Krawczyk, K. (2018). Observed Antibody Space: A Resource for Data Mining Next-Generation Sequencing of Antibody Repertoires. The Journal of Immunology, 201(8), 2502–2509. https://doi.org/10.4049/jimmunol.1800708
