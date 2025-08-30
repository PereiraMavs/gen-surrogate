#An algorithm for adaptive random testing based on fixed size candidate sets
import numpy as np
def fscs_algorithm(num_candidates=4, n_features=4, min_array=[0], max_array=[10]):
    print("Running FSCs algorithm...")
    
    # take an empty list to store selected candidates
    selected_candidates = []

    """
    # generate two random numbers
    #random_indices_1 = np.random.uniform(4.3, 7)
    #random_indices_2 = np.random.uniform(2.0, 4.4)
    #random_indices_3 = np.random.uniform(1.0, 5.1)
    #random_indices_4 = np.random.uniform(0.1, 1.8)
    """

    # create an empty list to store random indices
    random_indices = []
    for i in range(n_features):
        # generate random indices within the specified range
        print(min_array[i], max_array[i])
        random = np.random.uniform(min_array[i], max_array[i])
        random_indices.append(random)


    # append the random numbers to a list
    random_indices = np.array(random_indices)
    # put random indices in the selected candidates list as a pair
    selected_candidates.append(random_indices.tolist())

    # print the selected candidates
    #print("Selected candidates:", selected_candidates)
    #print("Random indices:", random_indices)

    # a loop to select candidates until the number of selected candidates is equal to num_candidates
    while len(selected_candidates) < num_candidates:

        # generate a new random index
        new_index = []
        for _ in range(5):
            new_array = []
            for i in range(n_features):
                new_value = np.random.uniform(min_array[i], max_array[i])
                new_array.append(new_value)
            new_index.append(np.array(new_array).tolist())

        D = 0
        final = np.array([])
        # a loop iterating over each item in new_index
        for item in new_index:

            di = float('inf')
            #initialize empty np array it
            it = np.array([])

            # a loop iterating over each selected candidate
            for candidate in selected_candidates:
                # calculate the euclidean distance between the new index and the candidate
                distance = np.linalg.norm(np.array(item) - np.array(candidate))
                # if the distance is less than di, update di
                if distance < di:
                    di = distance
                    it = item
            # if di is greater than D, update D and final
            if di > D:
                D = di
                final = it
        # append the final item to the selected candidates
        selected_candidates.append(list(final))
    
    return selected_candidates

# main function to test the fscs_algorithm
if __name__ == "__main__":
    # Example test cases
    test_cases = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
    num_candidates = 100

    # calculate run time
    import time
    start_time = time.time()

    # Run the FSCs algorithm
    selected = fscs_algorithm(num_candidates)
    print("Selected candidates:", selected)
    # make scatter plot of the selected candidates
    import matplotlib.pyplot as plt
    #selected = np.array(selected)

    end_time = time.time()
    print("Execution time:", end_time - start_time)

    #plt.scatter(selected[:, 0], selected[:, 1], color='red')
    #plt.title('FSCs Algorithm Selected Candidates')
    #plt.xlabel('X-axis')
    #plt.ylabel('Y-axis')
    #plt.legend()
    #plt.show()


    #print("Final selected candidates:", selected)