function u()
  
format long;

ai=3.041924;
af=0.099668;

%u=0.5299723830:0.0001:0.8;
u=0.53:0.0001:0.9;
T1=(ai-af)./(2*u);
w=sqrt(1+u.^2);
nz=1./w;
T2=2*acot(nz.*tan(w.*T1/2));
T=2*T1+T2;

plot(u,T/pi,'k','LineWidth',2)
hold on;
axis([0 0.9 1 6]);


end

