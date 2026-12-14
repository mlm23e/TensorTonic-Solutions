import math
from collections import Counter
import numpy as np
import threading

def tfidf_vectorizer(documents: list[str]) -> dict:
    """
    Returns a dictionary with tfidf_matrix and vocabulary.
    """
    # N -- total number of documents (number of rows)
    doc_N = len(documents)
    
    # global Counter for terms in all documents
    corpus_counter = Counter()
    # list of Counter objects, one for each document
    document_counters = list()
    
    # for each document
    for doc in documents:
        # tokenize (lowercase and no whitespace) and sort
        terms = doc.lower().split()
        terms.sort()
        # create a document counter to add to the list document_counters
        doc_counter = Counter(terms)
        del terms
        # add to the list
        document_counters.append(doc_counter)
        # update the global counter for our vectorization
        corpus_counter.update(doc_counter)
        # delete doc_counter to free memory
        del doc_counter

    # sort the global counter
    corpus_counter = dict(sorted(corpus_counter.items()))
    # vocabulary (number of columns)
    vocabulary = list(corpus_counter.keys())
    vocab = len(vocabulary)

    # construct matrix
    result = np.zeros(shape=(doc_N, vocab), dtype=np.float64)

    # for term in vocabulary
    for index, term in enumerate(vocabulary):
        # store the tf for each document in a list
        tf_list = list()
        for doc in document_counters:
            tf_list.append(term_frequency(term, doc))
        # convert to a numpy array
        tf_list = np.asarray(tf_list)
        # determine the number of documents containing term
        df_term = np.float64(df(term, document_counters))
        # determine IDF using non-smoothed natural-log
        idf = math.log(doc_N / df_term)
        # scale the TF array by the IDF
        column = np.multiply(idf, tf_list)
        # assign the array as the word's corresponding column in the result
        result[:, index] = column
        
        
        


    return dict({"tfidf_matrix" : result, "vocabulary": vocabulary})
        
        
        
        
        
        
        
    



    

"""
Returns the term-frequency as a np.float64 number when given a document (Counter) and a term (string). If length of the document list is zero, this function returns 0. Otherwise, it returns the term frequency for the given term in the document using the collections. Counter data type. 
"""
def term_frequency(term: str, document : Counter) -> np.float64:
    size_d = document.total()
    if document[term] >= 0 and size_d > 0:
        return np.float64(document[term]) / size_d
    else :
        return 0.0

"""
This function loops through a list of Counter dicts for each document and returns the document frequency for the given @term. 
"""
def df(term: str, document_counts: list[dict])-> int:
    docs_with_term = 0
    for doc in document_counts:
        if doc[term] > 0:
            docs_with_term += 1
    return docs_with_term