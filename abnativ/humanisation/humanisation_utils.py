# (c) 2023 Sormannilab and Aubin Ramon
#
# Util functions for humanisation using the AbNatiV model.
#
# ============================================================================

from ..model.alignment.mybio import print_Alignment_pap
from ..model.scoring_functions import abnativ_scoring, cdr1_aho_indices, cdr2_aho_indices, cdr3_aho_indices, fr_aho_indices
from ..model.alignment.structs import Gly_X_Gly_sasa_standard_radiiMax, Term_resMax
from ..model.alignment.mybio import ThreeToOne

from pkg_resources import resource_filename

from typing import Tuple

from paretoset import paretoset
from collections import defaultdict

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
import pandas as pd

from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley

from ImmuneBuilder import NanoBodyBuilder2




def predict_struct_vhh(seq: str, name_seq: str, o_dir: str, scheme: str='AHo') -> Tuple[str,str] :
    '''Predict the structure of a nanobody using the NanobodyBuilder2

    Parameters
    ----------
        - seq : str
            Sequence string 
        - name seq: str 
        - o_dir: str
        - scheme: 
            Alignement numbering used to annotate the residues in the prediction

    Returns
    -------
        - dict with saved embs
    '''

    predictor = NanoBodyBuilder2(numbering_scheme=scheme)

    seq_dict = {'H': seq}

    # NanoBodyBuilder2 structure prediction
    nanobody = predictor.predict(seq_dict)
    aho_pdb_file = os.path.join(o_dir, f'{name_seq}_aho_nanobuilder.pdb')
    nanobody.save(aho_pdb_file)
    ch_id='H'

    return aho_pdb_file, ch_id


def print_chimera_mutations_code(wt_seq: str, hum_seq: str, pdb_file: str, ch_id: str, 
                                 output_dir: str, name_seq: str) -> Tuple[list,list]:
    '''
    Print the chimera code for visualisation.

    Returns
    -------
        - chimeratxt: list of str
            Write  the chimera code as follows 'A21.V' for an alanine at PDB position 21
            of the chain V, useful for CamSol combination
        - chimeraXtxt: list of str
            Write chimeraX code as follows '/A:21' fon a residue at PDB position 21 which has 
            been mutated, useful for visualisation'''

    chimera_output_dir = os.path.join(output_dir, 'chimera_codes')

    if not os.path.exists(chimera_output_dir):
        os.makedirs(chimera_output_dir)

    # Remove alignement if there is
    wt_seq = wt_seq.replace('-','')
    hum_seq = hum_seq.replace('-','')

    # Compare sequence with pdb sequence to extract their PDB numbering
    chimera_codes,chimerax_codes = list(), list()
    parser = PDBParser()
    ab_chain = parser.get_structure('struct', pdb_file)[0][ch_id]

    for k, res in enumerate(ab_chain):
        resname = res.resname
        id = res.id[1]

        if resname == 'HOH': continue 

        resletter = ThreeToOne[resname]

        if resletter != wt_seq[k]:
            raise EOFError('PDB seq does not match WT seq, BE CAREFUL')
        
        if wt_seq[k]!=hum_seq[k]:
            chimera_codes.append(resletter+str(id)+'.'+ch_id)
            chimerax_codes.append(str(id))

    # Save the chimera codes
    chimera_txt = os.path.join(chimera_output_dir, f'{name_seq}_chimera_mut_codes.txt')
    with open(chimera_txt, 'w') as f: 
        f.write(','.join(chimera_codes))

    chimerax_txt = os.path.join(chimera_output_dir, f'{name_seq}_chimeraX_mut_codes.txt')
    with open(chimerax_txt, 'w') as f: 
        f.write('/'+ch_id+':'+','.join(chimerax_codes))

    return chimera_txt, chimerax_codes

## ENHANCED SAMPLING METHOD ##

def plot_dms_average(dms_average_dependence:list, fp_save:str) -> None:
    '''Plot the average dependence profile on the mutation 
    of all other positions within the sequence of each position obtained
    via a prior deep mutational scanning study'''

    sns.set(font_scale = 0.8)
    sns.set_style('white', {'axes.spines.right':False, 'axes.spines.top': False,
                                'xtick.bottom': True, 'ytick.left': True})

    fig, ax= plt.subplots(figsize=(6,3))

    ax.plot(dms_average_dependence,color = 'C1',alpha=0.8,linewidth = 1.8)
    ax.tick_params(left=True, bottom=True)
    ax.set_xlabel('Residue position', fontsize=9)
    ax.set_ylabel('Score', fontsize=9)
    ax.set_title('Average dependence on the mutations on every other positions',size=13, pad=12)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.11), frameon=False, markerscale=3, fontsize=9)

    plt.tight_layout()

    #Save plots
    plt.savefig(fp_save, dpi=100, bbox_inches='tight')


def get_no_gap_idx(al_seq: str) -> list:
    '''Get the gap indexs of an aligned sequence'''
    no_gap_idx = list()
    for k, res in enumerate(al_seq):
        if res != '-':
            no_gap_idx.append(k)
    return no_gap_idx


def compute_dms_map(seq:str, nat: str, is_VHH:bool, fp_folder_deep_mutations:str, 
                    alphabet:list, name_seq:str):
    '''Deep Mutational Scanning study of a given sequence. 

    For a given position, each of the other positions is individually mutated into 
    all available amino acid residues (19 possibilities). Across all mutated positions 
    and all available mutations, the differences between the AbNatiV score of the mutants 
    and of the WT are calculated. These differences are then averaged into a single value 
    quantifying the position under scrutiny dependence on the mutation 
    of all other positions within the sequence. 

    Parameters
    ----------
        - seq: str
            Unaligned string sequence
        - nat: str
            Type of AbNatiV nativeness to do the study on
        - is_VHH: bool
            If True, considers the VHH seed for the alignment, more suitable when aligning nanobody sequences
        - fp_folder_deep_mutations: str
            Path where to save the mutated sequences as a single .fa file in a this folder and figures
        - alphabet: list
            A list of string with the residues composing the sequences
        - name_seq: str 

    Returns
    -------
        - ng_dms_map: np.array
            [NO GAPS] a square matrix of length len(al_wt_seq) with:
                -> rows = how the mutation to this position affect the other ones
                -> columns = how this position is affected whent he other ones are mutated
        - ng_dms_avg_dep: list
            a list of lenght len(dms_map) with the average dependence for each position of dms_map
        - dms_map: np.array
            [NO GAPS] a square matrix of length len(al_wt_seq) with:
                -> rows = how the mutation to this position affect the other ones
                -> columns = how this position is affected whent he other ones are mutated
        - dms_avg_dep: list
            a list of length len(dms_map) with the average dependence for each position of dms_map
    '''

    #Score WT
    wt_vh_seq_abnativ_df, wt_vh_profile_abnativ_df = abnativ_scoring(nat, seq, batch_size=1,mean_score_only=False, 
                                                                    do_align=True, is_VHH=is_VHH, verbose=False)
    wt_vh_bnativ_profile = wt_vh_profile_abnativ_df['AbNatiV VH Residue Score'].to_list()
    al_wt_seq = ''.join(wt_vh_seq_abnativ_df['aligned_seq'])
    
    #Generate all mutations
    fp_mut_sata = deep_mutate_to_txt(al_wt_seq, fp_folder_deep_mutations, alphabet, name_seq)
    
    #Scoring all mutations of the DMS
    dms_vh_seq_abnativ_df, dms_vh_profile_abnativ_df = abnativ_scoring(nat, fp_mut_sata, batch_size=128,mean_score_only=False, 
                                                                    do_align=False, is_VHH=is_VHH, verbose=True)
    
    #Initialise the scanning
    mean_profile_pposi = list()
    posi=0
    saved_mut_profiles_at_posi = list()
    no_gap_idx = get_no_gap_idx(al_wt_seq)

    #Iterate other mutants
    for uniq_id in dms_vh_seq_abnativ_df['seq_id']:
        split = uniq_id.split('_')
        posi_being_mutated = int(split[-2])
        if posi_being_mutated == posi:
            vh_mut_profile = dms_vh_profile_abnativ_df[dms_vh_profile_abnativ_df['seq_id']==uniq_id][f'AbNatiV {nat} Residue Score'].to_list()
            saved_mut_profiles_at_posi.append(vh_mut_profile)
        else:
            #Saving for each posi a mean of the profiles when being deeply mutated
            mean_profile_pposi.append(np.mean(saved_mut_profiles_at_posi, axis=0))
            #Reset the saved profiles for next position
            saved_mut_profiles_at_posi = list([vh_mut_profile])
            #Go to enxt position
            posi += 1
            
    #Add the last position after the loop finishes
    mean_profile_pposi.append(np.mean(saved_mut_profiles_at_posi, axis=0)) 
    
    wt_baseline = np.array([wt_vh_bnativ_profile for k in range(len(al_wt_seq))])
    dms_map = np.absolute(mean_profile_pposi - wt_baseline)
    ng_dsm_map = dms_map[:,no_gap_idx][no_gap_idx,:] #Remove gaps
    
    #Computing the median dependence when the other positions are mutated
    dms_avg_dep = give_averaged_position_dependence_dms(dms_map)
    ng_dms_avg_dep = give_averaged_position_dependence_dms(ng_dsm_map) #No gaps
    
    #Plot the average dependence profile
    fp_save = os.path.join(fp_folder_deep_mutations, f'{name_seq}_avg_dms_dep.png')
    plot_dms_average(ng_dms_avg_dep, fp_save)

    return ng_dsm_map, ng_dms_avg_dep, dms_map, dms_avg_dep


def give_averaged_position_dependence_dms(dms_map: np.array) -> list:
    '''Average at each position their dependence when everyother positions 
    are mutated (so no diag)

    Parameters
    ----------
        - dms_map : np.array
            Deep mutational scanning map, a square matrix with
                -> rows = how the mutation to this position affect the other ones
                -> columns = how this position is affected whent he other ones are mutated

    Returns
    -------
        - a list of lenght len(dms_map) 
        with the average dependence for each position of dms_map
    '''

    # Exclude the diagonal
    mask_diag=~np.eye(len(dms_map),dtype=bool)

    # loop on columns
    vals= [c[mask_diag.T[j]] for j,c in enumerate(dms_map.T)]
    means=[np.mean(va) for va in vals]

    return means

def deep_mutate_to_txt(seq_aligned_wt:str, save_deep_mut_folder:str, 
                       alphabet:list, name_seq:str) -> str:
    
    '''Deep mutate a given aligned sequence over the whole alphabet and save it 
    as a fasta file in a folder

    Parameters
    ----------
        - seq_aligned_wt: a string sequence
        - save_deep_mut_folder: a string path to save the mutated sequences as a single .fa file in a this folder
        - alphabet: a list of string with the residues composing the sequences
        - name_seq: str nme of the sequence

    Returns
    -------
        - the filename of the saved fasta file
    '''
    
    if not os.path.exists(save_deep_mut_folder):
        os.makedirs(save_deep_mut_folder)

    mutated_seqs = []
    mutated_seqs.append(seq_aligned_wt)
    len_seq_aligned = len(seq_aligned_wt)

    fp_mut_data =  os.path.join(save_deep_mut_folder, 'dms_' + name_seq + '.fa')
    
    with open(fp_mut_data, 'w') as f:
        for i in range(len_seq_aligned):
            single_mut_seq = list(seq_aligned_wt)
            wt_res = single_mut_seq[i]
            if wt_res != '-':
                for k, res in enumerate(alphabet):
                    if res != wt_res and res != '-':
                        single_mut_seq[i] = res
                        f.write(f'>{name_seq}_{i}_{k}\n')
                        f.write(''.join(single_mut_seq) + '\n')
    
    return fp_mut_data



def rasa_selection_posi_to_humanise(seq, nat, is_VHH, fp_pdb_file: str='pdb_file.pdb', 
                                    ch_id: str='H', threshold_rasa_score: float=0.15) -> list:
    '''Select the residues with a RASA score >= threshold_rasa_score.
    
    Parameters
    ----------
        - seq: str
            Unaligned string sequence
        - nat: str
            Type of AbNatiV nativeness to do the study on
        - is_VHH: bool
            If True, considers the VHH seed for the alignment, more suitable when aligning nanobody sequences
        - fp_pdb_file: str
            Path to the pdb file
        - ch_id: str
            Chain id of the protein in the PDB file
        - threshold_rasa_score: float
            Ratio of RASA to use as a cutoff to select residues. The higher the cutoff is
            the more solvent exposed will be the selected residues

    Returns
    -------
        - List of the selected positions'''

    selected_aho_positions = list()

    # Compute AbNatiV profile 
    wt_vh_seq_abnativ_df, wt_vh_profile_abnativ_df = abnativ_scoring(nat, seq, batch_size=1,mean_score_only=False, 
                                                                    do_align=True, is_VHH=is_VHH, verbose=False)

    ng_df_vh_profile = wt_vh_profile_abnativ_df.loc[wt_vh_profile_abnativ_df['aa']!='-'] 

    # Compute RASA 
    p = PDBParser(QUIET=1)
    sr = ShrakeRupley()

    struct = p.get_structure(wt_vh_profile_abnativ_df['seq_id'][0], fp_pdb_file)
    sr.compute(struct, level="R")

    # Compute rasa of each res in the given pdb
    dict_rasa = dict()
    for res in struct[0][ch_id]:
        aho_id = res.id[1]
        if res.resname == 'HOH': continue
        if aho_id==0 or aho_id==149:
            norm_fact = Term_resMax[res.resname]
        else:
            norm_fact = Gly_X_Gly_sasa_standard_radiiMax[res.resname]
        dict_rasa[aho_id] = (res.sasa/norm_fact, ThreeToOne[res.resname])

    # RASA selection 
    for aho_posi in ng_df_vh_profile['AHo position']:
        abnativ_res = list(ng_df_vh_profile[ng_df_vh_profile['AHo position']==aho_posi]['aa'])[0]
        pdb_res = dict_rasa[aho_posi][1]

        if aho_posi not in dict_rasa:
            print('\n [ATTENTION] Given pdb structure is not complete, could not calculate the RASA of each residue.\n \
                  Missing residues were including by default. Please provide a complete structure or \
                  use the structure prediction option.\n')    
        elif abnativ_res != pdb_res:
            raise ValueError(f'At AHo position {aho_posi}, the residue {abnativ_res} in al_wt_seq (aligned by AbNatiV) does not match the residue {pdb_res} \
                             in the pdb file. Use the structure prediction option to avoid this problem')
        else:
            if dict_rasa[aho_posi][0]>=threshold_rasa_score:
                # Framework selection
                if aho_posi in fr_aho_indices:
                    selected_aho_positions.append(aho_posi)

    return selected_aho_positions




def single_point_mutation(al_wt_seq:str, aho_posi:int, wt_vh_score:float, wt_vhh_score:float, 
                             allowed_substitutions_per_aho_position: dict, perc_allowed_decrease_vhh:float, 
                             a:float, b:float, verbose: bool) -> Tuple[bool, str, float, float]:
    '''Single point mutation of a aligned sequence scoring the AbNatiV VHH and VH nativeness. 

    We select the mutant which increases the most the VH-AbNatiV score (i.e., highest ΔVH) 
    and which does not decrease the VHH-AbNatiV score by more than perc_allowed_decrease_vhh decrease 
    (i.e., perc_allowed_decrease_vhh decrease tolerance of ΔVHH). 
    
    This selection process is governed by the multi-objective function: aΔVH+bΔVHH. 
    
    If no better mutant is found, the procedure continues to the next position. 

    If a mutant is found, the sequence is updated and the process of selecting positions for mutation 
    recommences to ensure no over positions are depreciated by this new mutation. 

    Parameters
    ----------
        - al_wt_seq: str
            Aligned string sequence
        - aho_posi: int
            AHo position to try mutations on
        - wt_vh_score: float
            AbNatiV VH sequence score, for comparison at the very end
        - wt_vhh_score: float
            AbNatiV VHH sequence score, for comparison at the very end
        - allowed_substitutions_per_aho_position: dict
            Dict with keys will be AHo numbers, values will be allowed substitutions 
            according to the PSSM criteria 
        - perc_allowed_decrease_vhh:float
            Maximun ΔVHH score decrease allowed for a mutation 
        - a: float
            Used in multi-objective selection function: aΔVH+bΔVHH
        - b: float
            Used in multi-objective selection function: aΔVH+bΔVHH
        - verbose: bool

    Returns
    -------
        - is_posi_mutated: bool
            Flag to know if position has been mutated
        - al_mut_seq: str
            Aligned sequence of the new mutant sequence
        - mut_vh_score_best: float
            New AbNatiV VH score
        - mut_vhh_score_best: float
            New AbNatiV VHH score

    '''

    posi = aho_posi-1
    res_wt = [*al_wt_seq][posi]

    #Init with the WT as best
    res_best, ΔVH_best, ΔVHH_best, mut_vh_score_best, mut_vhh_score_best = res_wt, 0, 0, wt_vh_score, wt_vhh_score 

    for mut in allowed_substitutions_per_aho_position[aho_posi] :
        if res_wt == mut: continue

        mut_seq = [*al_wt_seq]
        mut_seq[posi] = mut
        mut_seq = ''.join(mut_seq)

        #Score mutant
        mut_vh_seq_abnativ_df, mut_vh_profile_abnativ_df = abnativ_scoring('VH', mut_seq, batch_size=1,mean_score_only=True, do_align=False, verbose=False)
        mut_vhh_seq_abnativ_df, mut_vhh_profile_abnativ_df = abnativ_scoring('VHH', mut_seq, batch_size=1,mean_score_only=True, do_align=False, verbose=False)

        mut_vh_score = mut_vh_seq_abnativ_df['AbNatiV VH Score'][0]
        mut_vhh_score = mut_vhh_seq_abnativ_df['AbNatiV VHH Score'][0]

        ΔVH = mut_vh_score - wt_vh_score 
        ΔVHH = mut_vhh_score - wt_vhh_score

        if verbose: print(f'\n{res_wt} (WT) at posi {posi} tries {mut}, gives ΔVH: {ΔVH} / ΔVHH" {ΔVHH}')

        #Condition acceptance the mutation
        if ΔVH>=0:
            # Metropolis acceptance criterion 
            if ΔVHH >=0:
                if ΔVH >= ΔVH_best:
                    res_best, ΔVH_best, ΔVHH_best, mut_vh_score_best, mut_vhh_score_best = mut, ΔVH, ΔVHH, mut_vh_score, mut_vhh_score
            else:
                if abs(ΔVHH) <= perc_allowed_decrease_vhh*wt_vhh_score:
                    # Select best mutation
                    if a*ΔVH + b*ΔVHH >= a*ΔVH_best + b*ΔVHH_best:
                        res_best, ΔVH_best, ΔVHH_best, mut_vh_score_best, mut_vhh_score_best = mut, ΔVH, ΔVHH, mut_vh_score, mut_vhh_score

    # Print results
    if res_best == res_wt:
        if verbose: print(f'\n=> For AHo-position {posi+1}, can not find a better res with a higher humanness score than {res_wt}')
        is_posi_mutated = False
    else:
        if verbose: print(f'\n=> Mutation at AHo-position {posi+1} accepted from {res_wt} to {res_best} accepted')
        is_posi_mutated = True
        
    # Update sequence
    al_mut_seq = [*al_wt_seq]
    al_mut_seq[posi] = res_best
    al_mut_seq = ''.join(al_mut_seq)

    return is_posi_mutated, al_mut_seq, mut_vh_score_best, mut_vhh_score_best


def vhh_humanisation_of_selected_posis(wt_seq: str, is_VHH: bool, name_seq:str, threshold_abnativ_score:float, 
                                    allowed_aho_positions: list, dms_average_dependence: list,
                                    perc_allowed_decrease_vhh:float, a: float, b: float, verbose: bool) -> str:
    '''
    Humanise a WT nanobody sequence using AbNatiV assessment on allowed_aho_positions.

    Allowed mutations are PSSM-VH enriched residues.
    We mutate the positions ordered by their average depedence on other positions being mutated to
    guide the convergence towards good mutants. 

    The final sequence generated is the one which improves the most the humanness without impacting too much the 
    VHH-nativeness (see single_point_mutation criteria)

    Parameters
    ----------
        - wt_seq: str
            Unaligned string sequence
        - is_VHH: bool
            If True, considers the VHH seed for the alignment, more suitable when aligning nanobody sequences
        - name_seq: str
        - threshold_abnativ_score: float
            Bellow the AbNatiV VH threshold score, a position is considered as a liability
        - allowed_aho_positions: list
            List of int, being the allowed AHo positions to do the mutation on
        - dms_average_dependence: list
            A list of length len(dms_map) with the average dependence for each position of dms_map
        - perc_allowed_decrease_vhh:float
            Maximun ΔVHH score decrease allowed for a mutation 
        - a: float
            Used in multi-objective selection function: aΔVH+bΔVHH
        - b: float
            Used in multi-objective selection function: aΔVH+bΔVHH
        - verbose: bool

    Returns
    -------
        - str: final unaligned humanised sequence

    '''
    # VH assessment
    wt_vh_seq_abnativ_df, wt_vh_profile_abnativ_df = abnativ_scoring('VH', wt_seq, batch_size=1,mean_score_only=False, do_align=True, is_VHH=is_VHH, verbose=False)
    al_wt_seq = ''.join(wt_vh_seq_abnativ_df['aligned_seq'])
    wt_vh_score = wt_vh_seq_abnativ_df['AbNatiV VH Score'][0]

    # VHH assessement
    wt_vhh_seq_abnativ_df, wt_vhh_profile_abnativ_df = abnativ_scoring('VHH', al_wt_seq, batch_size=1,mean_score_only=False, do_align=False, verbose=False)
    wt_vhh_score = wt_vhh_seq_abnativ_df['AbNatiV VHH Score'][0]

    saved_original_wt_vh_score, saved_original_wt_vhh_score = wt_vh_score, wt_vhh_score
    saved_original_seq = wt_seq

    # Check positions with AbNatiV-VH scores  
    to_mutate_aho_positions, to_mutate_dms_average_dependence  = list(), list()
    for aho_posi in allowed_aho_positions:
        posi = aho_posi-1
        if wt_vh_profile_abnativ_df['AbNatiV VH Residue Score'][posi] <= threshold_abnativ_score:
            to_mutate_aho_positions.append(aho_posi)
            to_mutate_dms_average_dependence.append(dms_average_dependence[posi])

    # Compute PSSM-allowed mutations at each position
    forbidden_mut = ['-', 'C', 'M']
    low_frequency_cutoff_pssm = 0.01
    pssm_allowed_substitutions_per_aho_position = get_dict_pposi_allowed_muts(low_frequency_cutoff_pssm, forbidden_mut, is_brute=False)

    flag_tried_everything = False

    nb_mut_accepted=0
    ori_nb_pois_to_mutate= len(to_mutate_aho_positions)

    # Iterate over positions to mutate and update them when a mutation is accepted 
    while len(to_mutate_aho_positions)>0 and not flag_tried_everything:

        sorted_to_mutate_aho_positions = [x for _, x in sorted(zip(to_mutate_dms_average_dependence, to_mutate_aho_positions))]

        if verbose: print('To mutate positions ', sorted_to_mutate_aho_positions)

        # Mutate the positions ordered by their average depedence on other positions being mutated
        # if a mutation is accepted, update the sequence and starts the while loop again
        # if no mutations are accepted at one position, goes to the next one until the end of the list
        # and terminates humanisation (flag_tried_everything)
        for k, aho_posi in enumerate(sorted_to_mutate_aho_positions):
            is_posi_mutated, al_mut_seq, mut_vh_score_best, mut_vhh_score_best = single_point_mutation(al_wt_seq, aho_posi, wt_vh_score, wt_vhh_score, 
                                                                                                        pssm_allowed_substitutions_per_aho_position, 
                                                                                                        perc_allowed_decrease_vhh, a, b, verbose)
            
            # Update the new WT sequence
            al_wt_seq, wt_vh_score, wt_vhh_score = al_mut_seq, mut_vh_score_best, mut_vhh_score_best

            if is_posi_mutated: 
                nb_mut_accepted+=1
                wt_vh_seq_abnativ_df, wt_vh_profile_abnativ_df = abnativ_scoring('VH', al_wt_seq, batch_size=1,mean_score_only=False, do_align=False, verbose=False)
                
                # Re-assess the laibles posiiotns with a low humanness score, in case a new position has now a low humanness
                to_mutate_aho_positions, to_mutate_dms_average_dependence  = list(), list()
                for allowed_aho_posi in allowed_aho_positions:
                    allowed_posi = allowed_aho_posi-1 
                    if wt_vh_profile_abnativ_df['AbNatiV VH Residue Score'][allowed_posi] <= threshold_abnativ_score:
                        to_mutate_aho_positions.append(allowed_aho_posi)
                        to_mutate_dms_average_dependence.append(dms_average_dependence[allowed_posi])
                
                break

            elif k+1 == len(sorted_to_mutate_aho_positions):
                flag_tried_everything = True

    final_seq = ''.join(al_wt_seq).replace('-','')

    # Print results
    if verbose: print(f'\n{nb_mut_accepted} position(s) mutated (Could be several time at the same position) out of {ori_nb_pois_to_mutate} positions originally')

    print(f'\n{name_seq} WT sequence (VH: {saved_original_wt_vh_score}, VHH: {saved_original_wt_vhh_score})\n{saved_original_seq}')
    print(f'\n{name_seq} AbNatiV humanised sequence (VH: {wt_vh_score}, VHH: {wt_vhh_score})\n{final_seq}')

    count_mut = sum(1 for a, b in zip(saved_original_seq, final_seq) if a != b)

    print(f'=====> Final number of mutations {count_mut}')

    return final_seq




def get_dict_pposi_allowed_muts(low_frequency_cutoff:float, forbidden_mut: list, is_brute: bool) -> dict:
    '''Returns a dict with keys will be AHo numbers, values will be allowed substitutions 
    according to the PSSM criteria (i.e., log>=0 and low_freq_cutoof) in both human and VHH (of is_brute)
    
    Parameters
    ----------
        - low_frequency_cutoff: float
        - forbidden_mut: list of strs
            All residues forbidden to mutate into
        - is_brute: bool
            If False, only consider VH-PSSM allowed 
            If True, also consider VHH-PSSM allowed mutation which is more restrictive (smaller space sample)
            
    Returns
    -------
        - dict with keys will be AHo numbers, values will be allowed substitutions 
            according to the PSSM criteria 

    '''

    alphabet_pssm = np.array(['-','A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 
                              'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y'])
    
    #Fetch PSSMs data to find pssm-allowed mutations at each position
    pssms_dir = resource_filename(__name__, "pssms")

    with open(os.path.join(pssms_dir, 'VH_log2_pssm.npy'), 'rb') as f: humVH_log2_pssm = np.load(f)
    with open(os.path.join(pssms_dir, 'VH_pssm.npy'), 'rb') as f: humVH_pssm = np.load(f)
    with open(os.path.join(pssms_dir, 'VHH_log2_pssm.npy'), 'rb') as f: VHH_log2_pssm = np.load(f)
    with open(os.path.join(pssms_dir, 'VHH_pssm.npy'), 'rb') as f: VHH_pssm = np.load(f)

    # keys will be AHo numbers, values will be allowed substitutions according to the PSSM criteria we have
    pssm_allowed_substitutions_at_position = {} 
    
    for AHo in range(1,150) :
        j=AHo-1 # switch to index
        hum_allowed = alphabet_pssm[np.where( (humVH_log2_pssm[:,j] > 0)  & (humVH_pssm[:,j] > low_frequency_cutoff))[0]]

        if is_brute:
            VHH_allowed = alphabet_pssm[np.where( (VHH_log2_pssm[:,j] > 0) & (VHH_pssm[:,j] > low_frequency_cutoff) )[0]]
            pssm_allowed_substitutions_at_position[AHo] = [aa for aa in hum_allowed if aa in VHH_allowed and aa not in forbidden_mut]
        else: 
            pssm_allowed_substitutions_at_position[AHo] = [aa for aa in hum_allowed if aa not in forbidden_mut]

    return pssm_allowed_substitutions_at_position



def score_and_subplot_profile_with_ref(axs: plt.axes, id_subplot: int, seq_wt: str, seq_hum: str, seq_ref: str, 
                                       model_type: str, name_seq: str, name_seq_ref: str, is_VHH: bool) -> None:
    '''
    Plot for given plt.axes, the AbNatiV VHH and VH profiles of the WT and humanised sequences
    along with a ref sequence if provided.
    '''
    
    df_mean_wt, df_profile_wt = abnativ_scoring(model_type, seq_wt, batch_size=1,mean_score_only=False, do_align=True, is_VHH=is_VHH, verbose=False)
    df_mean_hum, df_profile_hum = abnativ_scoring(model_type, seq_hum, batch_size=1,mean_score_only=False, do_align=True, is_VHH=is_VHH, verbose=False)

    seq_wt = ''.join(df_profile_wt['aa'].tolist())
    seq_hum = ''.join(df_profile_hum['aa'].tolist())
    
    scores_wt = df_profile_wt[f'AbNatiV {model_type} Residue Score'].tolist()
    scores_hum = df_profile_hum[f'AbNatiV {model_type} Residue Score'].tolist()
    
    # Add CDRs
    axs[id_subplot].axvspan(cdr1_aho_indices[0]-1,cdr1_aho_indices[-1]-1, alpha=0.06, color='forestgreen')
    axs[id_subplot].axvspan(cdr2_aho_indices[0]-1,cdr2_aho_indices[-1]-1, alpha=0.06, color='forestgreen')
    axs[id_subplot].axvspan(cdr3_aho_indices[0]-1,cdr3_aho_indices[-1]-1, alpha=0.06, color='forestgreen')

    wt_nativ = round(df_mean_wt[f'AbNatiV {model_type} Score'][0],3)
    hum_nativ = round(df_mean_hum[f'AbNatiV {model_type} Score'][0],3)
    
    # Add Ref sequence if required 
    if seq_ref is not None:
        df_mean_ref, df_profile_ref = abnativ_scoring(model_type, seq_ref, batch_size=1,mean_score_only=False, do_align=True, is_VHH=is_VHH, verbose=False)
        seq_ref = ''.join(df_profile_ref['aa'].tolist())
        scores_ref = df_profile_ref[f'AbNatiV {model_type} Residue Score'].tolist()

        ref_nativ = round(df_mean_ref[f'AbNatiV {model_type} Score'][0],3)
        axs[id_subplot].plot(scores_ref, linestyle ='-.', linewidth = 5, alpha=0.15, color='black', label=f'{name_seq_ref} (REF): {ref_nativ} AbNatiV')
        axs[id_subplot].annotate('$\\bf{REF~-}$', xy=(-4.64, 1.0175), xycoords='data', annotation_clip=False, fontsize=18) 


    axs[id_subplot].plot(scores_wt, linewidth = 5, alpha=0.65, color='darkorange', label=f'Precursor (WT): {wt_nativ} AbNatiV')
    axs[id_subplot].plot(scores_hum, linestyle ='--', linewidth = 5, alpha=0.95, color='mediumpurple', label=f'Humanised (HUM): {hum_nativ} AbNatiV')
    
    
    # Bold selected residues mutated
    axs[id_subplot].xaxis.set_ticks(np.arange(0, len(seq_wt), 1.0))
    both_seqs = list()
    for i, res in enumerate(seq_wt):
            if res != seq_hum[i]:
                both_seqs.append( seq_ref[i] + '\n$\\bf{' + seq_wt[i] + '}$'+ '\n'+ '$\\bf{' + seq_hum[i] + '}$')
            else:
                both_seqs.append( seq_ref[i] + '\n'+ seq_wt[i] + '\n' + seq_hum[i])


    axs[id_subplot].set_xticklabels(both_seqs, fontsize=18)
    axs[id_subplot].tick_params(axis='x', which='major', pad=3)
    axs[id_subplot].xaxis.set_label_position('top')
    axs[id_subplot].set_ylabel(f'AbNatiV {model_type}\nResidue Score', fontsize = 25, labelpad =14)
    axs[id_subplot].set_xlabel('Sequence', fontsize = 25, labelpad =14)
    
    axs[id_subplot].xaxis.tick_top()

    # Add WT/HUM annotation 
    axs[id_subplot].annotate('$\\bf{~WT~-}$', xy=(-4.65, 1.01265), xycoords='data', annotation_clip=False, fontsize=18) 
    axs[id_subplot].annotate('$\\bf{HUM~-}$', xy=(-5.2, 1.008), xycoords='data', annotation_clip=False, fontsize=18) 

    if model_type == 'VHH':
        subtitle = '$\\bf{VHH-Nativeness~Profiles}$'
    else: 
        subtitle = '$\\bf{Humanness~Profiles}$'
    
    axs[id_subplot].set_title(subtitle, fontsize=28, pad=10)

    leg = axs[id_subplot].legend()
    for legobj in leg.legendHandles:
        legobj.set_linewidth(8.0)
    title_legend = '$\\bf{' + name_seq.replace('_','~') + '}$'
    axs[id_subplot].legend(loc='lower left', title=title_legend, frameon=True,  edgecolor = 'w', 
                           title_fontsize=28, fontsize=25, framealpha=0.5)




def score_and_plot_abnativ_profile_with_ref(seq_wt: str, seq_hum: str, is_VHH: bool, name_seq: str, 
                                            seq_ref: str, name_seq_ref: str, folder_save: str) -> None:
    '''
    Plot the AbNatiV VHH and VH profiles of the WT and humanised sequences
    along with a ref sequence if provided.

    Parameters
    ----------
        - seq_wt: str
            Unaligned WT sequence
        - seq_hum: str
            Unaligned humanised sequence
        - is_VHH: bool
            If True, considers the VHH seed for the alignment, more suitable when aligning nanobody sequences
        - name_seq: str
        - seq_ref: str 
            If None, does not plot any references in the profiles. If str, will plot it
        - name_seq_ref: str
        - folder_save: str
            Directory where to save the figures
            
    '''
    sns.set(font_scale = 2.2)
    sns.set_style('white', {'axes.spines.right':False, 'axes.spines.top': True, 'axes.spines.bottom': False,
                                    'xtick.bottom': False,'xtick.top': True, 'ytick.left': True, 'xtick.labeltop':True})
    fig, axs = plt.subplots(2, figsize=(40,16))

    # Plot VH
    score_and_subplot_profile_with_ref(axs, 0, seq_wt, seq_hum, seq_ref, 'VH', name_seq, name_seq_ref, is_VHH)
    score_and_subplot_profile_with_ref(axs, 1, seq_wt, seq_hum, seq_ref, 'VHH', name_seq, name_seq_ref, is_VHH)

    plt.tight_layout()
    plt.savefig(os.path.join(folder_save, f'abnativ_hum_profiles_{name_seq}.png'), dpi=250, bbox_inches='tight')




## BRUTE METHOD ##

def brute_selection_mutation_pposi_to_humanise(pssm_allowed_substitutions_at_position:dict, al_wt_seq:str, 
                                               df_vh_abnativ_profile: pd.DataFrame, df_vhh_abnativ_profile: pd.DataFrame, threshold_abnativ_score:float, allowed_aho_positions: list= fr_aho_indices,
                                               verbose: bool= True) -> list:
    
    """Returns a list of str of available mutant sequences based on AbNatiV liabilities (VHH and VH) and PSMM (VHH and VH)
    allowed mutations.
    At least return the WT res for each position. If there are potential mutants,  for a position it will 
    be for instance : 'AGV'.
    
    Parameters
    ----------
        - pssm_allowed_substitutions_at_position: dict
            dict with keys will be AHo numbers, values will be allowed substitutions 
            according to the PSSM criteria
        - al_wt_seq: str
            Aligned WT sequence
        - df_vh_abnativ_profile: pd.DataFrame
            AbNatiV dataframe profile of VH-assessment
        - df_vhh_abnativ_profile: pd.DataFrame
            AbNatiV dataframe profile of VHH-assessment
        -threshold_abnativ_score: float
            Bellow the AbNatiV VH threshold score, a position is considered as a liability
        - allowed_aho_positions: list
            List of int, being the allowed AHo positions to do the mutation on
        - verbose: bool
            
    Returns
    -------
        - dict with keys will be AHo numbers, values will be allowed substitutions 
            according to the PSSM criteria 
    """

    # get available mutations 
    absolute_max_number_of_seqs=1e5

    mutation_options = []
    combinatorial_space_size=1
    liabilities_skipped_no_pssm_options = []
    flagged_as_AbNativ_liability, flagged_as_pssm_liability=[],[]
    
    not_aho_posi=0
    for AHo in range(1,150) :
        j=AHo-1 # switch to index
        wt_res=al_wt_seq[j]
        mutation_options+= [wt_res] # this is done so that at the very least there is the WT sequence as an option
        if wt_res=='-':
            continue
        not_aho_posi += 1
        if AHo not in allowed_aho_positions: continue
        # potentially mutable because exposed and poor humanness/nativeness

        if (df_vh_abnativ_profile['AbNatiV VH Residue Score'][j] < threshold_abnativ_score or df_vhh_abnativ_profile['AbNatiV VHH Residue Score'][j] < threshold_abnativ_score) : 
            flagged_as_AbNativ_liability += [AHo]
            # at least one pssm allowed mutation at this liability site
            if len(pssm_allowed_substitutions_at_position[AHo])>0 : 
                mutation_options[-1] += ''.join([ aa for aa in pssm_allowed_substitutions_at_position[AHo] if aa!=al_wt_seq[j]]) # add those that are different from WT residues
                combinatorial_space_size*=len(mutation_options[-1])
            else :
                liabilities_skipped_no_pssm_options +=[ AHo ]
        # not a CDR position, where WT residue is not among pssm-allowed
        elif len(pssm_allowed_substitutions_at_position[AHo])>0 and AHo in fr_aho_indices and al_wt_seq[j] not in pssm_allowed_substitutions_at_position[AHo] :
            flagged_as_pssm_liability+=[ AHo ]
            mutation_options[-1] += ''.join([ aa for aa in pssm_allowed_substitutions_at_position[AHo] if aa!=al_wt_seq[j]]) # add those that are different from WT residues
            combinatorial_space_size*=len(mutation_options[-1])
    if verbose: 
        print(mutation_options)
        print("combinatorial_space_size = %d\n"%(combinatorial_space_size))
        print('flagged_as_AbNativ_liability', len(flagged_as_AbNativ_liability), flagged_as_AbNativ_liability)
        print('flagged_as_pssm_liability', len(flagged_as_pssm_liability), flagged_as_pssm_liability)

    if combinatorial_space_size > absolute_max_number_of_seqs :
        print("Exceeded absolute_max_number_of_seqs=%d recommend to abort with control+C"%(absolute_max_number_of_seqs))

    return mutation_options


def brute_selection_of_mutants(name_seq: str, wt_vh_seq_abnativ_df: pd.DataFrame, wt_vhh_seq_abnativ_df:pd.DataFrame, 
                               brute_vh_seq_abnativ_df: pd.DataFrame, brute_vhh_seq_abnativ_df: pd.DataFrame,
                               perc_allowed_decrease_vhh: float, output_dir: str, pdb_dir: str, fig_fp_save: str, 
                               pdb_file: str, ch_id: str, seq_ref: str=None, name_seq_ref: str=None, verbose: bool=True):
    '''Humanise a single nanobody wt_seq sequence via AbNatiV VH and VHH assessments
    using a brute force sampling which tries every combinations of PSSM-allowed mutations (VHH and VH).

    The space sample is smaller than in the enhanced sampling but it samples all of it.

    Parameters
    ----------
        - name_seq: str
        - wt_vh_seq_abnativ_df: pd.DataFrame
            AbNatiV dataframe profile of VH-assessment of WT
        - wt_vhh_seq_abnativ_df: pd.DataFrame
            AbNatiV dataframe profile of VHH-assessmentv of WT
        - brute_vh_seq_abnativ_df: pd.DataFrame
            AbNatiV dataframe profile of VH-assessment of all brute sequences
        - brute_vhh_seq_abnativ_df: pd.DataFrame
            AbNatiV dataframe profile of VHH-assessmentv of all brute sequences
        - perc_allowed_decrease_vhh: float
            Maximun ΔVHH score decrease allowed for a mutation 
        - output_dir:str
            Directory where to save files
        - pdb_dir: str
            Directory where to save predicted pdb structures
        -fig_fp_save: str
            Folder where to save the profiles of pareto set
        - pdb_file: str
            Filepath to the pdb file of the wt_seq
        - ch_id: str
            Chain id of the pfb pdb_file
        - seq_ref: str 
            If None, does not plot any references in the profiles. If str, will plot it
        - name_seq_ref: str
        - verbose: bool
            
    Returns
    -------
        - dict with keys will be AHo numbers, values will be allowed substitutions 
            according to the PSSM criteria 
    '''
    
    wt_seq = wt_vh_seq_abnativ_df['aligned_seq'][0]
    wt_vh_score = wt_vh_seq_abnativ_df['AbNatiV VH Score'][0]
    wt_vhh_score = wt_vhh_seq_abnativ_df['AbNatiV VHH Score'][0]

    allowed_hum_seqs = defaultdict(list)
    for k, id in enumerate(brute_vh_seq_abnativ_df['seq_id']):
        

        ΔVH = brute_vh_seq_abnativ_df['AbNatiV VH Score'][k] - wt_vh_score
        ΔVHH = brute_vhh_seq_abnativ_df['AbNatiV VHH Score'][k] - wt_vhh_score
        count_mut = sum(1 for a, b in zip(wt_seq, brute_vh_seq_abnativ_df['input_seq'][k]) if a != b)
        if id!=brute_vhh_seq_abnativ_df['seq_id'][k]:
            raise Exception('ID VH not the same than ID VHH')
        
        if ΔVH >= 0:
            if ΔVHH >= - perc_allowed_decrease_vhh*wt_vhh_score:
                allowed_hum_seqs['seq_id'].extend([id])
                allowed_hum_seqs['VH'].extend([brute_vh_seq_abnativ_df['AbNatiV VH Score'][k]])
                allowed_hum_seqs['VHH'].extend([brute_vhh_seq_abnativ_df['AbNatiV VHH Score'][k]])
                allowed_hum_seqs['Diff-VH'].extend([ΔVH])
                allowed_hum_seqs['Diff-VHH'].extend([ΔVHH])
                allowed_hum_seqs['count_mut'].extend([count_mut])
                allowed_hum_seqs['aligned_seq'].extend([brute_vh_seq_abnativ_df['input_seq'][k]])

    df_allowed_hum_seqs = pd.DataFrame.from_dict(allowed_hum_seqs)
    df_allowed_hum_seqs.to_csv(os.path.join(output_dir, f'{name_seq}_brute_allowed_mutants.csv'))

    #swarmplot
    sns.set_theme()
    sns.set(font_scale = 1)
    sns.set_style('white', {'axes.spines.right':True, 'axes.spines.top':True,
                        'xtick.bottom': True, 'ytick.left': True})
    plt.subplots(figsize=(6,6))

    Data = df_allowed_hum_seqs[['count_mut','Diff-VH']]
    sns.swarmplot(data = Data, x='count_mut', y='Diff-VH')
    plt.title(f'Swarm plot {name_seq}')
    plt.savefig(os.path.join(fig_fp_save, f'{name_seq}_brute_swarm_plot.png'), dpi=800, bbox_inches='tight')

    #paretoplot
    df_pareto = df_allowed_hum_seqs[['Diff-VH','count_mut']]
    mask = paretoset(df_pareto, sense=["max", "min"])

    df_pareto = df_allowed_hum_seqs
    df_pareto_set = df_allowed_hum_seqs[mask]
    df_pareto_set.to_csv(os.path.join(output_dir, f'{name_seq}_pareto_set.csv'))

    #Print all png and structures of the pareto set
    dict_all_seqs={name_seq+'_wt':wt_seq}
    predict_struct_vhh(wt_seq.replace('-',''), name_seq+'_wt', pdb_dir)

    fp_pareto_mut = os.path.join(output_dir, f'{name_seq}_pareto_mut_brute.fa')
    if verbose: print(f'Select best mutant from the pareto set on ΔVH and nb of mutations space and save them in {fp_pareto_mut}.\n')
    with open(fp_pareto_mut, 'w') as f:
        for k, hum_seq in enumerate(df_pareto_set['aligned_seq']):
            f.write(f'>{name_seq}+_brute_ +{str(k)}\n')
            f.write(hum_seq.replace('-','')+'\n')

            dict_all_seqs[name_seq + f'_{count_mut}']=hum_seq
            count_mut = list(df_pareto_set['count_mut'])[k]
            predict_struct_vhh(hum_seq.replace('-',''), name_seq+'_brute_' + str(k), pdb_dir)
            print_chimera_mutations_code(wt_seq, hum_seq, pdb_file, ch_id, pdb_dir, name_seq +'_brute_' + str(k))
            score_and_plot_abnativ_profile_with_ref(wt_seq.replace('-',''),  hum_seq.replace('-',''), True, name_seq +'_brute_' + str(k), seq_ref, name_seq_ref, fig_fp_save)

    sns.set_theme()
    sns.set(font_scale = 1)
    sns.set_style('white', {'axes.spines.right':True, 'axes.spines.top':True,
                        'xtick.bottom': True, 'ytick.left': True})
    fig, ax = plt.subplots(figsize=(6,6))

    cm = plt.cm.get_cmap('RdYlBu')
    plt.scatter(df_pareto_set['count_mut'], df_pareto_set['Diff-VH'], color='black', s=80, label='Pareto set')
    sc = plt.scatter(df_pareto['count_mut'], df_pareto['Diff-VH'], c=df_pareto['Diff-VHH'], s=20,cmap=cm)

    plt.colorbar(sc)
    plt.xlabel('Number of mutations')
    plt.ylabel('ΔVH AbNatiV')
    plt.legend()
    plt.title(f'Pareto optimal set {name_seq}')
    plt.savefig(os.path.join(fig_fp_save, f'{name_seq}_brute_pareto_plot.png'), dpi=800, bbox_inches='tight')

    # Print pap file 
    print_Alignment_pap(dict_all_seqs, os.path.join(output_dir,f'{name_seq}_hums.pap'), nchar_id=18)

    return



def xuniqueCombinationsPOSITIONALstr(list_of_strings, n=None):
    """
    xuniqueCombinationsPOSITIONALstr(['abc', 'AB'] ) -->['aA', 'bA', 'cA', 'aB', 'bB', 'cB']
    N= product([len(l) for l in list_of_list_items ])
    """
    if n is None:
        n = len(list_of_strings)
    if n == 0:
        yield ""
    else:
        for i in range(len(list_of_strings)):
            for cc in xuniqueCombinationsPOSITIONALstr(list_of_strings[i + 1 :], n - 1):
                j = -1
                while j < len(list_of_strings[i]) - 1:
                    j += 1
                    yield list_of_strings[i][j] + cc


def full_sequence_from_mut_option(mut_option, wt_seq, inds_of_mutations ) :
    '''
    # generate the full sequence for an option like 'KENAFQREVNQ', 'QENAFQREVNQ', 'KQNAFQREVNQ', ...
    # and also return number of mutations from wt
    assumes inds_of_mutations is sorted (which it should be)
    probably would be faster with a Biopython mutable_str or a list, but this should be good enough
    '''
    seq=''
    oldj=0
    nmuts=0
    for i,j in enumerate(inds_of_mutations) :
        seq+=wt_seq[oldj:j]+mut_option[i] # replace in str of WT the mutation at the index
        oldj=j+1
        if mut_option[i]!=wt_seq[j] :nmuts+=1
    seq+=wt_seq[oldj:]
    return seq,nmuts

