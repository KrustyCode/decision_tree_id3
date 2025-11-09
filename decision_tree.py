"""

 * Program Documentation: ID3 Decision Tree Implementation
 * --------------------------------------------------------
 * Description:
 *   This program demonstrates the implementation of the Decision Tree ID3 algorithm.
 *   The ID3 (Iterative Dichotomiser 3) algorithm is a classic machine learning method
 *   that selects the most informative attribute for data partitioning based on
 *   Entropy and Information Gain metrics.
 *
 * Features:
 *   - Calculates Entropy and Information Gain for each feature.
 *   - Recursively splits data to build a decision tree structure.
 *   - Supports categorical attributes.
 *
 * Limitations:
 *   - No pruning or post-processing steps are implemented.
 *   - No minimum data threshold is set for node splitting.
 *   - Only intended for educational and illustrative purposes.
 *
 * Usage:
 *   - Load a dataset in CSV format.
 *   - Specify the target (class) attribute.
 *   - Build and display the resulting decision tree structure (text base).
 *
 * Note:
 *   This program was created manually for learning and demonstration purposes.
 *   You are free to copy, modify, or adapt this source code as you wish.
 *
 * Author: KrustyCode
 * Language: Python
 * Algorithm: ID3 (Decision Tree Learning)

"""


# ==========================================================
# Import Dependencies
# ==========================================================
import pandas as pd
import math
from collections import Counter


# ==========================================================
# Class: Dataset
# ==========================================================
class Dataset(object):
    """
    A class for handling and structuring the dataset 
    used by the Decision Tree ID3 algorithm.
    """

    def __init__(self, path=None):
        """
        Initialize Dataset by loading a CSV file.

        Parameters
        ----------
        path : str, optional
            Path to the CSV dataset file.
        """
        self.data = pd.read_csv(path)
        self.target = None
        self.target_values = None
        self.features = None

    def grouping_attributes(self, target):
        """
        Identify target column and separate it from feature columns.

        Parameters
        ----------
        target : str
            Name of the target (label) column in the dataset.

        Raises
        ------
        ValueError
            If dataset not loaded or target not found in dataset.
        """
        if self.data is None:
            raise ValueError("Dataset not loaded. Please provide a valid path.")

        headers = self.data.columns.tolist()
        if target in headers:
            self.target = target
            self.target_values = set(self.data[target])
            headers.remove(target)
            self.features = headers
        else:
            raise ValueError(f"Target '{target}' not found in dataset columns!")
        

# ==========================================================
# Class: Node
# ==========================================================
class Node(object):
    """
    Represents a single node in the Decision Tree.
    Each node may contain sub-nodes (childs) and 
    corresponds to a specific category split.
    """

    def __init__(self, data=None, indexes=None, attributes=None, category=None, entropy=None):
        """
        Initialize a Node in the decision tree.

        Parameters
        ----------
        data : Dataset
            The dataset object.
        indexes : list
            List of row indexes belonging to this node.
        attributes : list
            List of remaining attributes available for splitting.
        category : str
            Category name for the current branch.
        entropy : float
            Calculated entropy for the node.
        """
        self.dataset = data
        self.data_indexes = indexes
        self.subset = self.dataset.data.loc[self.data_indexes]
        self.attributes_left = attributes
        self.category = category
        self.total_entropy = entropy
        self.childs = []
        self.splitter = None

    # ------------------------------------------------------
    def calculate_total_entropy(self):
        """
        Compute the total entropy of the current subset.
        """
        target = Counter(self.subset[self.dataset.target])
        sum_target = sum(target.values())
        entropy = {}

        for category in target:
            x = target[category] / sum_target
            entropy[category] = abs(-1 * (x * math.log2(x)))
        return entropy

    # ------------------------------------------------------
    def calculate_entropy(self, attribute):
        """
        Compute entropy for a specific attribute.
        """
        categories = set(self.subset[attribute])
        data = {}
        entropy = {}

        for category in categories:
            subset = self.subset[self.subset[attribute] == category]
            data[category] = Counter(subset[self.dataset.target])
            target_sum = sum(data[category].values())

            for value in data[category].values():
                x = value / target_sum
                entropy[category] = entropy.get(category, 0) + abs(-1 * (x * math.log2(x)))
        return entropy

    # ------------------------------------------------------
    def find_max_information_gain(self):
        """
        Determine the attribute with the highest Information Gain.
        Returns the best splitter and its entropy dictionary.
        """
        entropy = {}
        information_gain = {}

        if self.total_entropy is None:
            self.total_entropy = sum(self.calculate_total_entropy().values())

        for attribute in self.attributes_left:
            entropy[attribute] = self.calculate_entropy(attribute)
            information_gain[attribute] = self.total_entropy - sum(entropy[attribute].values())

        best_splitter = max(information_gain, key=information_gain.get)
        return best_splitter, entropy[best_splitter]

    # ------------------------------------------------------
    def split_node(self):
        """
        Split the node recursively based on the best attribute 
        until the subset cannot be split further.
        """
        target_category = set(self.dataset.data.loc[self.data_indexes, self.dataset.target])

        if len(target_category) == 1 or not self.attributes_left or self.total_entropy == 0:
            return

        self.splitter, split_entropy = self.find_max_information_gain()
        new_attributes = [attr for attr in self.attributes_left if attr != self.splitter]

        for category in split_entropy.keys():
            filtered_subset = self.subset[self.subset[self.splitter] == category]
            filtered_indexes = filtered_subset.index.tolist()

            new_node = Node(
                data=self.dataset,
                indexes=filtered_indexes,
                attributes=new_attributes,
                category=category,
                entropy=split_entropy[category]
            )

            self.childs.append(new_node)
            new_node.split_node()

    # ------------------------------------------------------
    def print_tree(self, depth=0):
        """
        Recursively print the decision tree structure.
        """
        indent = "  " * depth
        splitter_info = f" (split: {self.splitter})" if self.splitter else ""
        print(f"{indent}- Category: {self.category}, Entropy: {self.total_entropy}{splitter_info}")

        for child in self.childs:
            child.print_tree(depth + 1)


# ==========================================================
# Class: DecisionTreeID3
# ==========================================================
class DecisionTreeID3(object):
    """
    Main class to build and represent a Decision Tree using ID3.
    """

    def __init__(self):
        self.root = None
        self.dataset = None

    def build_tree(self, path, target):
        """
        Build the decision tree from the dataset file.

        Parameters
        ----------
        path : str
            Path to the CSV dataset file.
        target : str
            Target column name in the dataset.
        """
        self.dataset = Dataset(path)
        self.dataset.grouping_attributes(target)

        self.root = Node(
            data=self.dataset,
            indexes=self.dataset.data.index,
            attributes=self.dataset.features,
        )

        self.root.split_node()
        print("Tree successfully built!\n")
        self.root.print_tree()


# ==========================================================
# Program Entry Point
# ==========================================================
if __name__ == "__main__":
    document_path = "YOUR_DATASET_PATH"
    target_attribute = "DATASET_TARGET_NAME"

    decision_tree = DecisionTreeID3()
    decision_tree.build_tree(
        path=document_path,
        target=target_attribute
    )