for r in 80 20 15 11
do
	for d in 0.01 0.05 0.1 0.5
	do
		python3 plot_dynamics.py -R $r -d $d
	done
done
