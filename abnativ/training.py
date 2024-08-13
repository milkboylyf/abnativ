# (c) 2023 Sormannilab and Aubin Ramon
#
# Training of the AbNatiV model with the Pytorch Lightning module.
#
# ============================================================================

from .model.abnativ import AbNatiV_Model
from .model.onehotencoder import data_loader_masking_bert_onehot
from .model.alignment.mybio import anarci_alignments_of_Fv_sequences, data_loader_masking_bert_onehot_fasta

import os
import argparse
import yaml

import pytorch_lightning as pl
from pytorch_lightning.loggers import MLFlowLogger
from pytorch_lightning.callbacks import ModelCheckpoint


def run(args: argparse.Namespace):

      ## BUILDING MODULES ##
      with open(args.hparams, 'r') as f: 
            hparams = yaml.safe_load(f)

      model = AbNatiV_Model(hparams)
      
      ## ALIGNMENT AND DATA LOADING ##
      if args.do_align:
            #Train
            print(f'\n### ANARCI alignment of {args.train_filepath}###\n')
            VH,VK,VL,failed,mischtype = anarci_alignments_of_Fv_sequences(args.train_filepath, isVHH=args.is_VHH, del_cyst_misalign=True, run_parallel=args.npcu)
            recs = VH.to_recs()
            recs.extend(VK.to_recs())
            recs.extend(VL.to_recs())
            list_al_seqs_train = [str(rec.seq) for rec in recs]

            #Val
            print(f'\n### ANARCI alignment of {args.val_filepath}###\n')
            VH,VK,VL,failed,mischtype = anarci_alignments_of_Fv_sequences(args.val_filepath, isVHH=args.is_VHH, del_cyst_misalign=True, run_parallel=args.npcu)
            recs = VH.to_recs()
            recs.extend(VK.to_recs())
            recs.extend(VL.to_recs())
            list_al_seqs_val = [str(rec.seq) for rec in recs]

            train_loader = data_loader_masking_bert_onehot(list_al_seqs_train, hparams['batch_size'],
                        hparams['perc_masked_residues'], is_masking=True)
            val_loader = data_loader_masking_bert_onehot(list_al_seqs_val, hparams['batch_size'],
                              perc_masked_residues=0, is_masking=False)
      else:
            train_loader = data_loader_masking_bert_onehot_fasta(args.train_filepath, hparams['batch_size'],
                        hparams['perc_masked_residues'], is_masking=True)
            val_loader = data_loader_masking_bert_onehot_fasta(args.val_filepath, hparams['batch_size'],
                              perc_masked_residues=0, is_masking=False)

      ## TRAINING ##
      # fix seed for reproductibility
      pl.seed_everything(11)

      # Logging
      logger = MLFlowLogger(experiment_name=args.model_name, run_name=args.run_name)

      # Checkpointing
      ckpt_root_dir = os.path.join('checkpoints', args.run_name)
      ckpt_callback = ModelCheckpoint(ckpt_root_dir, save_top_k=-1) # to save every epoch

      trainer = pl.Trainer(limit_train_batches=1, limit_val_batches=hparams['limit_val_batches'], max_epochs=hparams['max_epochs'], 
                              deterministic=True, accelerator='auto', logger=logger, callbacks=[ckpt_callback])

      # Training 
      trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)







