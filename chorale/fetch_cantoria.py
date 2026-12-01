"""Download just the parts of the Cantoría dataset this needs: each singer's
solo track of "Virgen bendita sin par" and its CREPE pitch contour, read out
of the 861 MB zip by HTTP range requests (fetch_vocalset.fetch), about 25 MB.

  Cantoría Dataset: Cuesta, Gómez et al., Music Technology Group, Universitat
  Pompeu Fabra, 2022. CC BY 4.0. zenodo.org/records/5851070
  (A later upload of the same zip, zenodo.org/records/5878677, is marked CC BY-NC 4.0;
  these files are identical in both, and this fetches the CC BY 4.0 release.)

Usage: python -m chorale.fetch_cantoria   (into engine/datasets/cantoria/; files already there are skipped)
"""
from chorale.fetch_vocalset import ROOT, fetch

OUT = ROOT / 'engine' / 'datasets' / 'cantoria'
URL = 'https://zenodo.org/api/records/5851070/files/CantoriaDataset_v1.0.0.zip/content'
SONG = 'VBP'
PARTS = ('S', 'A', 'T', 'B')
FILES = {f'Audio/Cantoria_{SONG}_{p}.wav' for p in PARTS} | {f'F0_crepe/Cantoria_{SONG}_{p}.csv' for p in PARTS} | {'README.md'}


def wanted(name: str) -> bool:
    """A file of the zip this needs (they sit under CantoriaDataset_v1.0.0/)."""
    return not name.startswith('__MACOSX') and name.split('/', 1)[-1] in FILES


def main() -> None:
    print('Cantoría tracks:', fetch(URL, wanted, OUT), 'new', flush=True)

if __name__ == '__main__':
    main()
