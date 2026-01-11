from Sub_Functions.Read_data import Preprocessing
from Sub_Functions.Analysis import Analysis
from Sub_Functions.Evaluate import open_popup
from Sub_Functions.Plot import ALL_GRAPH_PLOT

DB = ["DB1", "DB2", "DB3"]  # These are the two DB which will be passed to the entire processing in the name of the datasets
# DB = ["DB2"]  # These are the two DB which will be passed to the entire processing in the name of the datasets

Choose = open_popup("Do you Complete Execution:?")  # POPUP Question

if Choose == "Yes":

    for i in range(len(DB)):
        # Preprocessing the data before sending it into the model
        Preprocessing(DB=DB[i])
        # Instance for created for the Analysis to perform performance and Comparative Analysis
        TP = Analysis(DB[i])
        # Performing the Comparative Analysis
        TP.COMP_Analysis()
        # Instance created for the Graph class for plotting
        TP.PERF_Analysis()

        Graph = ALL_GRAPH_PLOT()
        # This graph is used for plotting the graphs
        Graph.GRAPH_RESULT(DB[i])

else:

    for i in range(len(DB)):
        # Instance created for the Graph class for plotting
        Graph = ALL_GRAPH_PLOT()
        # This graph is used for plotting the graphs
        Graph.GRAPH_RESULT(DB[i])
