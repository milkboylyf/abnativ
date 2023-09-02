# (c) 2023 Sormannilab and Aubin Ramon
#
# Humanisation pipelines of nanobodies of AbNatiV VH and VHH assesments
#
# ============================================================================

import os

from ..model.onehotencoder import alphabet
from ..model.alignment.mybio import print_Alignment_pap
from ..model.alignment.mybio import renumber_Fv_pdb_file
from ..model.scoring_functions import abnativ_scoring, fr_aho_indices

from .humanisation_utils import rasa_selection_posi_to_humanise, vhh_humanisation_of_selected_posis, score_and_plot_abnativ_profile_with_ref, \
                                    compute_dms_map, get_dict_pposi_allowed_muts, brute_selection_mutation_pposi_to_humanise,xuniqueCombinationsPOSITIONALstr, \
                                    full_sequence_from_mut_option, print_chimera_mutations_code, predict_struct_vhh, brute_selection_of_mutants



def vhh_humanise_enhanced_sampling(wt_seq:str, name_seq:str, pdb_file: str, ch_id: str, seq_dir:str, allowed_user_aho_positions:list,
                          threshold_abnativ_score:float=.98,threshold_rasa_score:float=0.15, perc_allowed_decrease_vhh:float=2e-2,
                          a:float=.8,b:float=.2, seq_ref: str=None, name_seq_ref: str=None, verbose: bool=True) -> str: 
    ''' Humanise a single nanobody wt_seq sequence via AbNatiV VH and VHH assessments
    using an enhanced sampling method (see the different functions called) to converge
    towards a better humanised mutant. 

    Parameters
    ----------
        - wt_seq: str
            Unaligned sequence string 
        - name_seq: str
        - pdb_file: str
            Filepath to the pdb file of the wt_seq
        - ch_id: str
            Chain id of the pfb pdb_file
        - seq_dir:str
            Directory where to save files
        - allowed_user_aho_positions: list of int
            List of AHo positions allowed by the user to make mutation on
        - threshold_abnativ_score: float 
            Bellow the AbNatiV VH threshold score, a position is considered as a liability
        - threshold_rasa_score: float 
            Above this threshold, the residue is considered solvent exposed and is considered for mutation
        - perc_allowed_decrease_vhh: float
            Maximun ΔVHH score decrease allowed for a mutation 
        - a: float
            Used in multi-objective selection function: aΔVH+bΔVHH
        - b: float
            Used in multi-objective selection function: aΔVH+bΔVHH
        - seq_ref: str 
            If None, does not plot any references in the profiles. If str, will plot it
        - name_seq_ref: str
        - verbose: bool

    Returns
    -------
        - The unaligned final humanised sequence

    '''

    nat = 'VH'
    is_VHH = True
    
    # Create folder
    dms_dir = os.path.join(seq_dir, 'dms')
    if not os.path.exists(dms_dir): os.makedirs(dms_dir)

    # Compute the average dependence of mutations with DMS
    _, _, _, dms_avg_dep = compute_dms_map(wt_seq, nat, is_VHH, dms_dir, alphabet, name_seq)    

    # Rasa selection of aho positions
    if threshold_rasa_score == 0:
        allowed_rasa_aho_positions = list(range(1,150))
    else:
        allowed_rasa_aho_positions = rasa_selection_posi_to_humanise(wt_seq, nat, is_VHH, pdb_file, ch_id, threshold_rasa_score)

    # Intersection rasa and user allowed aho positions
    allowed_aho_positions = list(set(allowed_rasa_aho_positions) & set(allowed_user_aho_positions))

    # Humanisation
    humanised_seq = vhh_humanisation_of_selected_posis(wt_seq, is_VHH, name_seq, threshold_abnativ_score, allowed_aho_positions, 
                                                dms_avg_dep, perc_allowed_decrease_vhh, a, b, verbose)

    # Plot
    score_and_plot_abnativ_profile_with_ref(wt_seq, humanised_seq, is_VHH, name_seq, seq_ref, name_seq_ref, seq_dir)

    return humanised_seq



def vhh_humanise_brute(wt_seq:str, name_seq:str,  pdb_file: str, ch_id: str, output_dir:str, pdb_dir:str, allowed_user_aho_positions: str,
                             threshold_abnativ_score: float, threshold_rasa_score: float, perc_allowed_decrease_vhh: float,
                            seq_ref: str=None, name_seq_ref: str=None, verbose: bool=True) -> None: 
    '''Humanise a single nanobody wt_seq sequence via AbNatiV VH and VHH assessments
    using a brute force sampling which tries every combinations of PSSM-allowed mutations (VHH and VH).

    The space sample is smaller than in the enhanced sampling but it samples all of it.

    Parameters
    ----------
        - wt_seq: str
            Unaligned sequence string 
        - name_seq: str
        - pdb_file: str
            Filepath to the pdb file of the wt_seq
        - ch_id: str
            Chain id of the pfb pdb_file
        - output_dir:str
            Directory where to save files
        - pdb_dir: str
            Directory where to save predicted pdb structures
        - allowed_user_aho_positions: list of int
            List of AHo positions allowed by the user to make mutation on
        - threshold_abnativ_score: float 
            Bellow the AbNatiV VH threshold score, a position is considered as a liability
        - threshold_rasa_score: float 
            Above this threshold, the residue is considered solvent exposed and is considered for mutation
        - perc_allowed_decrease_vhh: float
            Maximun ΔVHH score decrease allowed for a mutation 
        - seq_ref: str 
            If None, does not plot any references in the profiles. If str, will plot it
        - name_seq_ref: str
        - verbose: bool
            
    Returns
    -------
        - dict with keys will be AHo numbers, values will be allowed substitutions 
            according to the PSSM criteria 
    '''

    nat = 'VH'
    is_VHH = True

    # Create folder
    fig_fp_save = os.path.join(output_dir, 'profiles')
    if not os.path.exists(fig_fp_save): os.makedirs(fig_fp_save)

    # Get allowed mutations at every AHo number
    forbidden_mut = ['-', 'C', 'M']
    low_frequency_cutoff_pssm = 0.01
    pssm_allowed_substitutions_at_position = get_dict_pposi_allowed_muts(low_frequency_cutoff_pssm, forbidden_mut, is_brute=True)

    # Score WT
    wt_vh_seq_abnativ_df, wt_vh_profile_abnativ_df = abnativ_scoring('VH', wt_seq, batch_size=1,mean_score_only=False, do_align=True, is_VHH=is_VHH, verbose=False)
    wt_vhh_seq_abnativ_df, wt_vhh_profile_abnativ_df = abnativ_scoring('VHH', wt_seq, batch_size=1,mean_score_only=False, do_align=True, is_VHH=is_VHH, verbose=False)
    al_wt_seq = ''.join(wt_vh_seq_abnativ_df['aligned_seq'])

    # Rasa selection of aho positions
    if threshold_rasa_score == 0:
        allowed_rasa_aho_positions = list(range(1,150))
    else:
        allowed_rasa_aho_positions = rasa_selection_posi_to_humanise(wt_seq, nat, is_VHH, pdb_file, ch_id, threshold_rasa_score)

    # Intersection rasa and user allowed aho positions
    allowed_aho_positions = list(set(allowed_rasa_aho_positions) & set(allowed_user_aho_positions))

    # Look at all the mutants possible based on PSSM and abnativ liabilities (VH and VHH)
    allowed_mutations_pposi = brute_selection_mutation_pposi_to_humanise(pssm_allowed_substitutions_at_position, al_wt_seq,
                                                                        wt_vh_profile_abnativ_df, wt_vhh_profile_abnativ_df, 
                                                                        threshold_abnativ_score, allowed_aho_positions, verbose)

    inds_that_may_have_mutaitons=[j for j,muts in enumerate(allowed_mutations_pposi) if len(muts)>1 ]
    options_at_inds = [allowed_mutations_pposi[j] for j in inds_that_may_have_mutaitons ]

    generator = xuniqueCombinationsPOSITIONALstr(options_at_inds) # the only drawback of the generator approach is that it does not tell you directly how many mutations away from wt each generated sequence is 
    all_seqs = [full_sequence_from_mut_option(muts, al_wt_seq, inds_that_may_have_mutaitons) for muts in generator]

    fp_all_mut = os.path.join(output_dir, f'{name_seq}_all_mut_brute.fa')
    with open(fp_all_mut, 'w') as f:
        for k, seq in enumerate(all_seqs):
            seq = seq[0]
            f.write(f'>{k}_brute_mut\n')
            f.write(seq+'\n')

    brute_vh_seq_abnativ_df, brute_vh_profile_abnativ_df = abnativ_scoring('VH', fp_all_mut, batch_size=128,mean_score_only=True, do_align=False, is_VHH=is_VHH, verbose=True)
    brute_vhh_seq_abnativ_df, brute_vhh_profile_abnativ_df = abnativ_scoring('VHH', fp_all_mut, batch_size=128,mean_score_only=True, do_align=False, is_VHH=is_VHH, verbose=True)

    #Pareto select and plot all mutants
    brute_selection_of_mutants(name_seq, wt_vh_seq_abnativ_df, wt_vhh_seq_abnativ_df, brute_vh_seq_abnativ_df, brute_vhh_seq_abnativ_df,
                               perc_allowed_decrease_vhh, output_dir, pdb_dir, fig_fp_save, pdb_file, ch_id,
                                seq_ref, name_seq_ref,verbose)

    return 



def abnativ_vhh_humanisation(wt_seq: str, name_seq: str, output_dir: str='abnativ_humanisation', pdb_file: str=None, ch_id: str=None, 
                             allowed_user_positions:list=fr_aho_indices, is_brute: bool=False, threshold_abnativ_score:float=.98,
                             threshold_rasa_score:float=0.15, perc_allowed_decrease_vhh:float=2e-2, a:float=.8,b:float=.2,
                             seq_ref: str=None, name_seq_ref: str=None, verbose: bool=True) -> None: 
    '''Run AbNatiV humanisation pipeline for nanobody sequences combining VH and VHH assessments.

    Two main methods are available:
        - enhanced sampling (is_brute=False)
        - brute force (is_brute=True)
    
    Parameters
    ----------
        - wt_seq: str
            Unaligned sequence string 
        - name_seq: str
        - output_dir:str
            Directory where to save files
        - pdb_file: str
            Filepath to the pdb file of the wt_seq
        - ch_id: str
            Chain id of the pfb pdb_file
        - allowed_user_aho_positions: list of int
            List of AHo positions allowed by the user to make mutation on (default: framework positions)
        - is_brute: bool
            If True, runs brute method rather than the enhanced sampling method
        - threshold_abnativ_score: float 
            Bellow the AbNatiV VH threshold score, a position is considered as a liability
        - threshold_rasa_score: float 
            Above this threshold, the residue is considered solvent exposed and is considered for mutation
        - perc_allowed_decrease_vhh: float
            Maximun ΔVHH score decrease allowed for a mutation
        - a: float
            Used in multi-objective selection function: aΔVH+bΔVHH
        - b: float
            Used in multi-objective selection function: aΔVH+bΔVHH
        - seq_ref: str 
            If None, does not plot any references in the profiles. If str, will plot it
        - name_seq_ref: str
        - verbose: bool
            
    Returns
    -------
        - dict with keys will be AHo numbers, values will be allowed substitutions 
            according to the PSSM criteria '''

    # Create folders
    if not os.path.exists(output_dir): os.makedirs(output_dir)

    seq_dir = os.path.join(output_dir, name_seq)
    if not os.path.exists(seq_dir): os.makedirs(seq_dir)

    pdb_dir = os.path.join(seq_dir, 'structures')
    if not os.path.exists(pdb_dir): os.makedirs(pdb_dir)

    # Aligned WT sequence to take into account additional terminal residues added during the alignment process
    wt_vh_seq_abnativ_df, wt_vh_profile_abnativ_df = abnativ_scoring('VH', wt_seq, batch_size=1,mean_score_only=False, 
                                                                    do_align=True, is_VHH=True, verbose=False)
    al_wt_seq = ''.join(wt_vh_seq_abnativ_df['aligned_seq'])

    # Predict no pdb available, use NanoBuilder2
    if pdb_file is None:
        aho_pdb_file, ch_id = predict_struct_vhh(al_wt_seq.replace('-',''), name_seq + '_abnativ_wt', pdb_dir)

    # Renumber PDB file into AHo numbering, not very robust yet 
    else: 
        aho_pdb_file = os.path.join(pdb_dir, os.path.basename(pdb_file).split('.')[0] + '_aho.pdb')
        try: 
            renumber_Fv_pdb_file(pdb_file, ch_id, None, scheme='AHo', outfilename=aho_pdb_file)
        except ValueError: 
            print('Difficulties to read PDB, please make sure it is as cleaned as possible or use the structure prediction option\
                   by writing "None" in the pdb_file option')

    try:
        # Run AbNatiV humanisation
        if not is_brute: 
            fp_hum_fa = os.path.join(seq_dir, f'abnativ_humanised_{name_seq}.fa')
            with open(fp_hum_fa, 'w') as f:
                print(f'\n## {name_seq} ##')
                id_wt = name_seq + '_abnativ_wt'
                f.write(f'>{id_wt}\n')
                f.write(al_wt_seq.replace('-','') + '\n')

                seq_hum =  vhh_humanise_enhanced_sampling(al_wt_seq.replace('-',''), name_seq, aho_pdb_file, ch_id, seq_dir, allowed_user_positions,
                                                threshold_abnativ_score, threshold_rasa_score, perc_allowed_decrease_vhh, a, b,
                                                seq_ref, name_seq_ref, verbose)
            
                id_hum = name_seq + '_abnativ_hum'
                f.write(f'>{id_hum}\n')
                f.write(seq_hum + '\n')

            # Final AbNatiV score and save
            vh_abnativ_df_mean, vh_abnativ_df_profile = abnativ_scoring('VH', fp_hum_fa, batch_size=1, mean_score_only=False, do_align=True, is_VHH=True)
            vhh_abnativ_df_mean, vhh_abnativ_df_profile = abnativ_scoring('VHH', fp_hum_fa, batch_size=1, mean_score_only=False, do_align=True, is_VHH=True)
            merge_abnativ_df = vh_abnativ_df_mean.merge(vhh_abnativ_df_mean, how='inner')
            merge_abnativ_df.to_csv(os.path.join(seq_dir, f'{name_seq}_hum_abnativ.csv'))

            # Print pap file 
            dict_all_seqs = {id_wt:wt_seq, id_hum:seq_hum}
            print_Alignment_pap(dict_all_seqs, os.path.join(seq_dir,f'abnativ_humanised_{name_seq}.pap'), nchar_id=18)

            # Model WT/HUM structures
            if pdb_file is not None : 
                pred_pdb_file, pred_ch_id = predict_struct_vhh(al_wt_seq.replace('-',''), id_wt, pdb_dir)
            else:
                pred_pdb_file, pred_ch_id = aho_pdb_file, ch_id
            predict_struct_vhh(seq_hum, id_hum, pdb_dir)
            
            print_chimera_mutations_code(al_wt_seq.replace('-',''), seq_hum, pred_pdb_file, pred_ch_id, pdb_dir, name_seq + '_pred_pdb')

            if pdb_file is not None:
                try:
                    print_chimera_mutations_code(al_wt_seq.replace('-',''), seq_hum, pdb_file, ch_id, pdb_dir, name_seq + '_real_pdb')
                except:
                    print('Could not print the chimera code for the real pdb. To be adressed.')

        else:
            # Run Brute force optimisation 
            vhh_humanise_brute(al_wt_seq.replace('-',''), name_seq, aho_pdb_file, ch_id, seq_dir, pdb_dir, allowed_user_positions,
                                      threshold_abnativ_score, threshold_rasa_score, perc_allowed_decrease_vhh,
                                      seq_ref, name_seq_ref)


    finally: 
        if pdb_file is not None: os.remove(aho_pdb_file)


