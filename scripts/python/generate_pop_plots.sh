for r in 80 20 17 15 13 12 11
do
	for t in 11.5 5.0 0.75
	do
		python3 plot_dynamics.py -R $r -t0 $t -tp $t -d 0.001 -T1 inf -T2 inf
	done
done
