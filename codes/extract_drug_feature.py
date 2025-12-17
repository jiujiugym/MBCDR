# Extract Drug features through Deepchem
import os
import rdkit
import deepchem as dc
from rdkit import Chem
import pandas as pd
import hickle as hkl


ccle_smile_path = '../data/CCLE/CCLE_smiles.csv'
ccle_smile = pd.read_csv(ccle_smile_path, sep=',', header=0, index_col=[0])
ccle_smile_dict = ccle_smile.to_dict()['isosmiles']
save_dir = '../data/Drug/ccle_drug_graph_feature'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)


for item in ccle_smile_dict.keys():
	molecules = []
	molecules.append(Chem.MolFromSmiles(ccle_smile_dict[item]))
	featurizer = dc.feat.graph_features.ConvMolFeaturizer()
	mol = featurizer.featurize(molecules=molecules)
	features = mol[0].atom_features
	degree_list = mol[0].deg_list
	adj_list = mol[0].canon_adj_list
	hkl.dump([features, adj_list, degree_list], '%s/%s.hkl' % (save_dir, item))
	print(item, "saved")
