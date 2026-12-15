import math
from collections import Counter
import numpy as np

def tfidf_vectorizer(documents: list[str]) -> dict:
    """
    Returns a dictionary with tfidf_matrix and vocabulary.
    """
    # N - total number of documents (# of rows)
    doc_N = len(documents)
    
    # counter for document frequencies (df dictionary)
    corpus_counter = Counter()
    # list of counters with term frequencies for each document
    document_counters = list()

    """
    construct:
        -term frequency per document (term-frequency)
        -document frequency per term (document-frequency) 
    """
    # for each document
    for doc in documents:
        # tokenize (lowercase and no whitespace)
        terms = doc.lower().split()
        # create a term counter for the document
        doc_counter = Counter(terms)
        
        # add to the list for each doc
        document_counters.append(doc_counter)
        # create/update the df dictionary
        corpus_counter.update(set(terms))
        
        # delete doc_counter and terms to free memory
        # del terms, doc_counter

    # sort the df dictionary
    corpus_counter = dict(sorted(corpus_counter.items()))
    
    # construct a vocabulary (number of columns)
    vocabulary = list(corpus_counter.keys())
    
    # construct a column lookup and idf lookup
    column_lookup = dict()
    idf_lookup = dict()
    for index, token in enumerate(vocabulary):
        column_lookup[token] = index
        df = corpus_counter[token]
        idf_lookup[token] = math.log(
            doc_N / float(df)
        )
        
    # construct result matrix
    # with shape (len(documents), len(vocabulary))
    result = np.zeros(
        shape=(doc_N, len(vocabulary)), 
        dtype=np.float64
    )

    
    # compute entries
    for row, count in enumerate(document_counters):
        size_d = count.total()
        rows = list()
        rows.append(row)
        vals = list()
        cols = list()
        for token, token_freq in count.items():
            col = column_lookup[token]
            idf = idf_lookup[token]
            cols.append(col)
            vals.append((token_freq / size_d) * idf)
        result[rows, cols] = vals

    return dict({"tfidf_matrix" : result, "vocabulary": vocabulary})