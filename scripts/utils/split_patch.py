import argparse
import os
import pandas as pd
import numpy as np
from    sklearn.model_selection import KFold
import  pickle as pkl
from sklearn.metrics import classification_report


def return_img(feature, res):
    converted_figure = []
    for item in feature:
        fig = item.reshape(res, res)
        patch_figure = []
        for i in range(0, res, 16):
            for j in range(0, res, 16):
                patch = fig[i:i+16, j:j+16]
                patch = patch.reshape(-1)
                assert len(patch) == 256
                patch_figure.append(patch)
        patch_figure = np.array(patch_figure)
        converted_figure.append(patch_figure)

    converted_figure = np.array(converted_figure)
    return converted_figure


def normalize(feature):
    norm_feature = []
    for item in feature:
        max_ = np.max(item)
        min_ = np.min(item)
        norm_feature.append((item-min_)/(max_-min_))
    return np.array(norm_feature) 


def split_patch(infile='protein', res=128, midfolder='data/csv_data', outfile='converted_protein'):
    try:
        train_data_df = pd.read_csv(f"{midfolder}/{infile}.txt")
    except FileNotFoundError:
        print(f"File not found: {midfolder}/{infile}.txt")
        return

    train_labels  = train_data_df['label'].values
    train_feature = train_data_df['figure'].values
    train_feature = np.array([item.split(" ") for item in train_feature]).astype(float)

    converted_train = return_img(train_feature, res)
    converted_train = normalize(converted_train)
    pkl.dump(converted_train, open(f"{midfolder}/{outfile}", "wb"))
    pkl.dump(train_labels, open(f'{midfolder}/label_{outfile}', 'wb'))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="""Main script of PhaSUIT.""")
    parser.add_argument('--infile', help='FASTA file of contigs',  default = 'protein')
    parser.add_argument('--res', help='resolution', type= int,  default = 128)
    parser.add_argument('--midfolder', help='pth of midfolder',  default = 'data/csv_data')
    parser.add_argument('--outfile', help='name of output',  default = 'converted_protein')
    inputs = parser.parse_args()

    split_patch(infile=inputs.infile, res=inputs.res, midfolder=inputs.midfolder, outfile=inputs.outfile)
