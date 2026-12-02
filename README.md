# Aircraft Engine Predictive Maintenance

The idea behind this project is to see whether machine learning can predict how much useful life an aircraft engine has left before it fails. The project uses NASA's C-MAPSS FD001 dataset, which contains 20,631 training observations collected from 100 simulated turbofan engines.

I wanted to compare three different approaches to the same problem: Linear Regression, Random Forest, and XGBoost. Along with the original sensor readings, the experiments also look at whether rolling averages and changes in sensor measurements help improve predictions.

XGBoost performed the best using the original features, with a mean absolute error of 17.93 cycles and an RMSE of 24.79 cycles. One interesting finding was that adding rolling features did not necessarily improve the results. They helped Linear Regression slightly but reduced the performance of both tree-based models.

**Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set (FD001) — [Download dataset (ZIP)](https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip)

## References

- Saxena, Abhinav, et al. "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation." *2008 International Conference on Prognostics and Health Management*, IEEE, 2008. [DOI](https://doi.org/10.1109/PHM.2008.4711414).
- NASA. [Prognostics Center of Excellence Data Set Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).
- Breiman, Leo. "Random Forests." *Machine Learning*, vol. 45, 2001, pp. 5–32. [DOI](https://doi.org/10.1023/A:1010933404324).
- Chen, Tianqi, and Carlos Guestrin. "XGBoost: A Scalable Tree Boosting System." *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, pp. 785–794. [DOI](https://doi.org/10.1145/2939672.2939785).
- Pedregosa, Fabian, et al. "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, vol. 12, 2011, pp. 2825–2830. [Paper](https://jmlr.org/papers/v12/pedregosa11a.html).
- McKinney, Wes. "Data Structures for Statistical Computing in Python." *Proceedings of the 9th Python in Science Conference*, 2010, pp. 56–61. [DOI](https://doi.org/10.25080/Majora-92bf1922-00a).
- Harris, Charles R., et al. "Array Programming with NumPy." *Nature*, vol. 585, 2020, pp. 357–362. [DOI](https://doi.org/10.1038/s41586-020-2649-2).
- Hunter, John D. "Matplotlib: A 2D Graphics Environment." *Computing in Science & Engineering*, vol. 9, no. 3, 2007, pp. 90–95. [DOI](https://doi.org/10.1109/MCSE.2007.55).

## Acknowledgement

ChatGPT was used to help with the project approach, writing and developing the Python code, and organizing the results and documentation. The reported results come from the actual model experiments.
