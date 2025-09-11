# (c) 2023 Sormannilab and Aubin Ramon
#
# Humanisation of VHH sequences using AbNatiV VH and VHH assesments.
#
# ============================================================================


from .model.alignment.mybio import anarci_alignments_of_Fv_sequences_iter
from .model.scoring_functions import fr_aho_indices
from .humanisation.vh_vl_humanisation_functions import abnativ_vh_vl_humanisation
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq

import argparse

def run(args: argparse.Namespace):

    ## Attention to be updated ## 
    # Find Fv chain type
    seq_records = [SeqRecord(Seq(args.input_seq_vl), id='light_chain')]
    VH, VK, VL, failed, mischtype = anarci_alignments_of_Fv_sequences_iter(seq_records, isVHH=False, verbose=False)

    if len(VK)>0:
        light_Fv_type = 'VKappa'
    elif len(VL)>0:
        light_Fv_type = 'VLambda'
    else:
        raise ValueError(f'Could not compute automtically the light_Fv_type (VKappa, VLambda) of the input light sequence')


    abnativ_vh_vl_humanisation(args.input_seq_vh, args.input_seq_vl, 'VH', light_Fv_type, args.output_id, args.output_directory, args.pdb_file, args.ch_id_vh,
                               args.ch_id_vl, fr_aho_indices, fr_aho_indices, args.is_Exhaustive, args.threshold_abnativ_score, args.threshold_rasa_score, 
                               args.forbidden_mut, verbose=True)
