Title: How we found the causes of rogue waves from data
Date: 2023-11-20
Tags: Science, Machine Learning, Geophysics, Python
Author: Dion
Featured: true
related_posts: bayesian-histograms-for-rare-event-classification

<figure>
    <img src="{static}/images/rogue-waves/hokusai.jpg" style="max-width: min(250px, 100%); margin: 0;">
    <img src="{static}/images/rogue-waves/rogue.jpg" style="max-width: min(250px, 100%); margin: 0;">
    <figcaption>Recreation of Hokusai's "Great wave off Kanagawa" in a wave tank. From <a href="https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/laboratory-recreation-of-the-draupner-wave-and-the-role-of-breaking-in-crossing-seas/65EA3294DAFD97A50C8046140B45F759">McAllister et al., 2018</a>.</figcaption>
</figure>

*This post summarizes three peer-reviewed papers that came out of my PhD: [FOWD: A Free Ocean Wave Dataset for Data Mining and Machine Learning](https://doi.org/10.1175/JTECH-D-20-0185.1), [Real-world rogue wave probabilities](https://doi.org/10.1038/s41598-021-89359-1), and [Machine-guided discovery of a real-world rogue wave model](https://doi.org/10.1073/pnas.2306275120).*

## Rogue waves

Imagine this:

> You are standing on the main deck of a ship, 4m above the water, on a voyage across the Atlantic. The sea is pretty calm, the waves are long and regular, and seem to be gently stroking the hull of the ship, well below your vantage point. But then you need to hop backwards. Your wet feet and the retreating water on the deck are the only sign left of the wave that just washed over the railing, and disappeared as fast as it came.

Or this:

> Your ship is navigating through a storm, and the sea is rough - waves are piling up, reaching heights of 8m and more. You are on the bridge, the highest point of the ship, 20m above the water. After every crest it feels like the vessel is dropping into a hole in the sea. Suddenly, you feel weightless for far too long. As the wall of water ahead smashes the bridge windows, you are enveloped by the cold sea.

What do both events have in common? They are examples of encounters with *rogue waves*.

A rogue wave is, by definition, any wave that is at least twice as high as the significant wave height (which is roughly the average wave height a trained human observer would report). This is what I set out to study for my PhD at the University of Copenhagen.

When I began to get into the research literature about them, I was stunned: Every study seemed to focus on something different! The candidates range from the linear superposition of many smaller waves to nonlinear focusing, interactions with currents, and crossing seas.

Now, a couple of years down the road, it seems like we have succeeded to shine some light on some of these processes.
**So, in this blog post, I'll walk you through how we used machine learning to find the physics behind rogue waves.**

Basically, the goal is that you will understand this poster of mine, and how we later turned it into an equation:

<figure>
    <a href="{static}/images/rogue-waves/egu-rogue-wave-poster.png">
        <img src="{static}/images/rogue-waves/egu-rogue-wave-poster-thumbnail.png">
    </a>
    <figcaption>Poster <a href="https://meetingorganizer.copernicus.org/EGU21/EGU21-1189.html">from a presentation I held at the General Assembly of the European Geosciences Union 2021</a>. (click for larger version)</figcaption>
</figure>

*This post is mostly about statistics and machine learning, so I won't get into too much detail about the rogue wave phenomenon. If you want to learn more about that, this description by [NOAA](https://oceanservice.noaa.gov/facts/roguewaves.html) is a good start, or this article in [Quanta magazine](https://www.quantamagazine.org/the-grand-unified-theory-of-rogue-waves-20200205/) that is really well written. And the [Rogue wave Wikipedia article](https://en.wikipedia.org/wiki/Rogue_wave) goes a bit more in depth on the various theories surrounding rogue wave formation.*

## Big data and little data

Rogue waves are rare, but not as rare as you might think. About 1 in 10,000 waves is a rogue wave, which means that we find about 1 of them per day at any given location. (This might sound scary, but keep in mind that a 2m wave in a 1m sea is also counted as a rogue wave, even though it isn't dangerous.)

Extreme events like rogue waves are *big data* and *little data* problems at the same time. You need to collect a lot of raw data, but you will usually have only few interesting events to work with. This means that you will need to use methods that scale well *and* are robust to sample size effects -- we will return to this in a bit.

First up, we need data. Lots of it.

<figure>
    <img src="{static}/images/rogue-waves/cdip.png" style="max-width: min(400px, 100%);">
    <figcaption>Locations of the 150+ CDIP measurement stations. Screenshot from <a href="https://cdip.ucsd.edu/m/deployment/station_view/">the CDIP station view</a>.</figcaption>
</figure>

We decided to scrape the entire [CDIP buoy database](https://cdip.ucsd.edu), which contains data from over 150 locations across the US and its overseas territories. This is hundreds of Gigabytes of data -- in total, it contains over 700 years of time series, sampled every 0.78 seconds. It is just based on the up and down motion of the buoys on the waves, and looks something like this:

<figure>
    <img src="{static}/images/rogue-waves/timeseries.png" style="max-width: min(250px, 100%);">
    <figcaption>An example timeseries. Shaded region indicates significant wave height.</figcaption>
</figure>

Now it is straightforward to just go through every wave in this dataset and record its height. We can also compute the significant wave height, and find all rogue waves in the dataset. But that is only half of the story: now we know which waves were rogue waves, but how do we identify patterns in this data?

[Our first paper](https://doi.org/10.1175/JTECH-D-20-0185.1) is about how we can transform these time series measurements into something that allows us to characterize the sea state. We find over 4 billion waves in total, and compute dozens of characteristic sea state parameters that describe the conditions in which each wave occurred (over a Terabyte of data). We call the result FOWD, the Free Ocean Wave Dataset, and it is freely available for anyone to use. So now that we have that, we can proceed with the analysis.

Now, remember how I said that we need to account for sample size effects? Why would that be the case when we have billions of data points?

Well, it's complicated. For one, rogue waves are rare, so we only have about 100,000 *positive* events (where a rogue wave occurred). That is a lot less than the 1.5 billion waves that are left after filtering (but luckily we can also learn something from the cases when a rogue wave did *not* occur). Secondly, we are interested in how the rogue wave risk varies with various parameters, so we will have to look at conditional probabilities. If we don't test for significance, how are we going to know whether we have enough data in a physical regime to make a statement? The next section describes how we approached this problem.

## Real-world rogue wave probabilities

Now, the goal is to learn how the probability of encountering a rogue wave ($p$) depends on the sea state ($X$). But we don't have access to $p$, only to observations $y$ which can be 1 (rogue wave) or 0 (no rogue wave).

The requirements for our machine learning algorithm are:

1. Must be able to handle a 10,000 to 1 class imbalance in non-separable data.
2. It should output well-calibrated probabilities, to make sure that we stay in a physically meaningful regime. For example, a prediction of $p = 0.5$ would be nonsensical, because rogue waves are outliers by definition -- every second wave being a rogue is impossible.
3. It has to deliver some sort of uncertainty estimate so we know whether we have enough data.
4. The goal isn't really to predict rogue waves, but to learn *why* they occur, so we need something interpretable.
5. Has to scale to billions of data points.

To make things worse, we have no idea how $p$ depends on $X$ -- is it a linear dependency? Are there jumps? Is there any dependence at all?

This is a tough list, and we couldn't really find anything that ticks all boxes, so we came up with our own method. The basic idea is to split every parameter into a number of bins $x_i$, and assume that $p$ is constant within each bin (this is basically a glorified histogram, and takes care of the fact that we don't have a functional form for $p$).

Then, we find $p(x_i)$ with some Bayesian data analysis. Assuming that the number of rogue wave measurements follows a binomial distribution, we find that $p$ is Beta distributed:

$$p(x_i) \sim \text{Beta}(n^+ + \alpha_0, n^- + \beta_0)$$

where $n^+$ is the number of rogue measurements within $x_i$, $n^-$ the number of non-rogue measurements, and $\alpha_0$ and $\beta_0$ represent a prior that ensures that we stay within the right probability range.

This gives us a full posterior distribution of the rogue wave probability in every bin, so we know exactly where the data supports a statement and where it doesn't. (I later turned this method into a Python package, which I describe in [a separate post]({filename}/blog/bayesian-histograms.md).)

Applying this to every sea state parameter shows us how the rogue wave probability depends on each of them. We then summarize how much the probability varies across the range of each parameter in a single number, which we call *predictive power*:

<figure>
    <img src="{static}/images/rogue-waves/pred-power-all-merged.png">
    <figcaption>Left: Rogue wave probability as a function of various sea state parameters, for waves exceeding 2.0 and 2.4 times the significant wave height (AI is the abnormality index, the ratio of wave height and significant wave height). Right: Univariate predictive power of each parameter.</figcaption>
</figure>

The clear winner is *crest-trough correlation*. It measures how likely a high crest is to be followed by a deep trough, which is the case in seas where the wave energy is concentrated in a narrow frequency band and waves travel in well-defined groups. Other measures of spectral bandwidth follow close behind. Parameters associated with nonlinear effects, like the Benjamin-Feir index and excess kurtosis, are much weaker predictors.

This is a strong hint that most real-world rogue waves come from linear superposition, which is the simplest of all candidate explanations. In fact, the observed probabilities roughly follow the Tayfun distribution (dashed line), a linear model for wave heights that depends only on crest-trough correlation.

## The hunt for the white whale

So far, our analysis only looked at 1 parameter at a time, so we still don't know how high the maximum rogue wave risk gets. What if all parameters can align with each other to create "hot corners" of feature space where we find significantly more rogue waves than so far?

Finding these regions in 12 dimensions is hard. In high-dimensional settings, histograms are useless, because the data is spread out too much.

Instead, we let a random forest partition the feature space for us. The basic idea is something like this:

<figure style="max-width: 100%;">
    <img src="{static}/images/rogue-waves/clustering.png" style="max-width: min(400px, 100%);">
    <figcaption>From raw data to regions of similar rogue wave risk, shown for 2 of the 12 dimensions.</figcaption>
</figure>

We take the raw measurements and fit a random forest classifier on it with a fixed number of samples per leaf (say, 100,000, i.e., about 10 rogue waves on average). Every leaf then corresponds to a box in feature space with a robust estimate of the rogue wave probability. Finally, we condense the predictions of the forest into a single decision tree, which splits the feature space into a handful of clusters of similar rogue wave risk. Then we can look at the riskiest clusters and see what they have in common:

<figure style="max-width: 100%;">
    <img src="{static}/images/rogue-waves/cluster-kde-all.png">
    <figcaption>Distribution of sea state parameters in the three clusters with the highest rogue wave risk, compared to all sea states with a crest-trough correlation above 0.75.</figcaption>
</figure>

So, did we find the white whale? Not really. The riskiest clusters have a rogue wave probability of about $2.5 \times 10^{-4}$, which is only a few times higher than average. All of them are long, gentle swells with a high crest-trough correlation, low steepness, and a narrow directional spread. Their kurtosis, on the other hand, looks just like everywhere else. As far as our data is concerned, there are no hidden corners of the ocean where rogue waves become dramatically more likely.

## From association to causation

We now have good evidence that crest-trough correlation is a very important predictive parameter for rogue waves. But that doesn't really tell us anything about the *causes* of rogue waves yet. How are we supposed to know whether a high crest-trough correlation is a direct cause of rogue waves, or whether we are looking at confounding? In fact, many of the parameters are correlated to each other:

<figure>
    <img src="{static}/images/rogue-waves/correlation-matrix.png" style="max-width: min(400px, 100%);">
    <figcaption>Correlation matrix of sea state parameters</figcaption>
</figure>

This is where [our third paper](https://doi.org/10.1073/pnas.2306275120) comes in. The idea is to start from what we already know about wave physics, and let machine learning fill in the gaps.

First, we drew up a causal graph that connects environmental conditions (like local winds) to sea state parameters, to the physical mechanisms that are thought to create rogue waves, and finally to the observed wave heights. This tells us which parameters are plausible direct causes, and we only show those to our model. A model that sees everything may prefer spurious associations over causal ones, simply because they are easier to learn.

Next, we trained an ensemble of neural networks on different subsets of these parameters. Each network is a sum of smaller networks, one for every causal pathway, which keeps the different physical mechanisms apart. To choose between them, we split the data into subsets with different physical characteristics (like deep and shallow water) and checked how consistently each model performs across them. A model that captures causal relationships should work equally well everywhere, while a model that relies on spurious associations usually doesn't. There turns out to be a clear trade-off between predictive performance and this kind of causal invariance, and we picked the model that balances both.

The winning model uses five parameters: crest-trough correlation, steepness, relative water depth, directional spread, and spectral bandwidth. Leaving out crest-trough correlation leads to catastrophic results, even when other bandwidth measures take its place.

Finally, we distilled the neural network into an equation through symbolic regression with [PySR](https://github.com/MilesCranmer/PySR). The result is a single exponential with five terms, most of which can be interpreted in the context of wave theory. The leading term is $-12 + 3.8\,r$, where $r$ is the crest-trough correlation. For comparison, expanding the Tayfun distribution around $r = 1$ gives $-12 + 4r$, so the model rediscovered existing theory purely from data. The remaining terms encode the effect of directional spread, weakly nonlinear effects in steep seas, and the role of water depth, and one of them may just be an artifact of our sensors.

Both the neural network and the equation predict rogue waves at unseen buoy stations better than existing wave theory, in all subsets of the data but one (very shallow water). And the equation is only marginally worse than the neural network it was distilled from.

## Outlook

Now you should have understood the main message of our papers -- that real-world rogue waves do seem to be caused mainly by linear superposition, and that crest-trough correlation is the best parameter to predict them. Directional spread and weakly nonlinear effects play a smaller role. And despite all nonlinear corrections, the classical Rayleigh distribution for linear, narrow-band waves remains an upper bound for the rogue wave risk we observe in the real ocean.

There are caveats, of course. Buoys only measure the sea surface at a single point, so we miss waves that formed elsewhere and traveled into the observation area, and systematic sensor biases can create spurious relationships. Still, when we published the last paper in 2023, crest-trough correlation was not part of ECMWF's operational rogue wave forecast, and I hope our results make a good case for including it.

There are some other things we studied in our papers, like the role of kurtosis (a measure for extremeness of a sea state), and how things are looking for rogue *crests*, but that would be too much to go into here.

Beyond rogue waves, I think the recipe itself might be the most useful outcome. Start from a causal graph, train flexible models, select them for invariance, and distill the result into an equation that domain experts can analyze, test, and argue with. This is one way in which machine learning can help with scientific discovery rather than just prediction. All code is available [on GitHub](https://github.com/dionhaefner/rogue-wave-discovery) if you want to try it on your own problem.
