import pandas as pd
import math
from collections import Counter

class Dataset(object):
    def __init__(self, path = None):
        self.data = pd.read_csv(path)
        self.target = None
        self.target_values = None
        self.features = None

    def grouping_attributes(self, target):
        if self.data is None:
            raise ValueError("Dataset not loaded. Please call read_dataset() first.")

        headers = self.data.columns.tolist()
        if target in headers:
            self.target = target
            self.target_values = set(self.data[target])
            headers.remove(target)
            self.features = headers

        else:
            raise ValueError(f"Target '{target}' not found in dataset columns!")


class Node(object):
    def __init__(self, data = None, indexes = None, attributes = None, category = None, entropy = None):
        self.dataset = data
        self.data_indexes = indexes
        self.subset = self.dataset.data.loc[self.data_indexes]
        self.attributes_left = attributes
        self.category = category
        self.total_entropy = entropy
        self.childs = []
        self.splitter = None
    
    def calculate_entropy(self, attribute):
        data = Counter(self.subset[attribute])
        data_sum = sum(data.values())
        entropy = {}

        for category in data:
            x = data[category]/data_sum
            entropy[category] = -1*(x*math.log2(x))
        
        return entropy
        

    def find_max_information_gain(self):
        entropy = {}
        information_gain = {}

        if self.total_entropy == None:
            self.total_entropy = sum(self.calculate_entropy(self.dataset.target).values())
    
        for atribute in self.attributes_left:
            entropy[atribute] = self.calculate_entropy(atribute)
            information_gain[atribute] = self.total_entropy - sum(entropy[atribute].values())

        best_spliiter = max(information_gain, key = information_gain.get)
        
        return best_spliiter, entropy[best_spliiter] 


    def split_node(self):
        target_category = set(self.dataset.data.loc[self.data_indexes, self.dataset.target])

        if len(target_category) == 1 or self.attributes_left == None:
            return
        
        self.splitter, split_entropy = self.find_max_information_gain()

        # buat salinan atribut yang tersisa tanpa 'splitter'
        new_attributes = [attribute for attribute in self.attributes_left if attribute != self.splitter]

        for category in split_entropy.keys():

            # filter baris yang memiliki atribut dengan kategori yang sama
            filtered_subset = self.subset[self.subset[self.splitter] == category]

            filtered_indexes = filtered_subset.index.tolist()

            # buat child node
            new_node = Node(
                data= self.dataset,
                indexes= filtered_indexes,
                attributes=new_attributes,
                category = category,
                entropy= split_entropy[category]
            )

            # tambahkan child dan lanjut split pada child
            self.childs.append(new_node)
            new_node.split_node()
        


class DecisionTreeID3(object):
    def __init__(self):
        self.root = None
        self.dataset = None

    def build_tree(self, path, target):
        self.dataset = Dataset(path)
        self.dataset.grouping_attributes(target)

        self.root = Node(
            data=self.dataset, 
            indexes=self.dataset.data.index, 
            attributes= self.dataset.features,
            )
        
        self.root.split_node()
        print("Berhasil")


if __name__ == "__main__":
    document_path = "dataset_pakaian.csv"
    target_attribute = "Kategori"

    decision_tree = DecisionTreeID3()
    decision_tree.build_tree(
        path = document_path,
        target = target_attribute
    )
