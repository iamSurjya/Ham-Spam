'''
File Name   : ham_spam_master.py
Description : This is a master file that is used to execute all steps in single click.
'''

from ham_spam_baseline_model import generate_baseline_model
from ham_spam_KeyBERT_model import generate_transformer_model

# # run base line model
def main():
    # # Generate basse line model
    generate_baseline_model()

    # # Generate KeyBERT model
    generate_transformer_model()

    
if __name__=="__main__":
    main()

