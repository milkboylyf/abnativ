# (c) 2023 Sormannilab and Aubin Ramon
#
# Humanisation of VH/VL sequences using pAbNatiV2 VH and VL paired assesments.
#
# ============================================================================


from .model.alignment.mybio import anarci_alignments_of_Fv_sequences_iter
from .model.scoring_functions import fr_aho_indices
from .humanisation.vh_vl_humanisation_functions import abnativ_vh_vl_humanisation_paired
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq

import argparse

def run(args: argparse.Namespace):

    abnativ_vh_vl_humanisation_paired(args.input_seq_vh, args.input_seq_vl, args.output_id, args.output_directory, args.pdb_file, args.ch_id_vh,
                               args.ch_id_vl, fr_aho_indices, fr_aho_indices, args.is_Exhaustive, args.threshold_abnativ_score, args.threshold_rasa_score, 
                               args.forbidden_mut, verbose=True)
